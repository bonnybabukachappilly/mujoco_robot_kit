"""Kinematics-only Dobot Nova 5 model for tests: no meshes, dummy inertia."""

import numpy as np

JOINTS = [f"joint_{i}" for i in range(1, 7)]
HOME = np.radians([0, 0, -90, 0, 90, 0])

# MuJoCo refuses a moving body without mass. The values do not affect kinematics.
_INERTIAL = '<inertial pos="0 0 0" mass="1" diaginertia="0.01 0.01 0.01"/>'

XML = f"""
<mujoco model="nova5_kinematics">
  <compiler angle="radian"/>
  <worldbody>
    <body name="base_link">
      <body name="link_1" pos="0 0 0.24">
        {_INERTIAL}
        <joint name="joint_1" axis="0 0 1" range="-6.28 6.28"/>
        <body name="link_2" quat="0.491193 0.49119 0.508657 -0.508654">
          {_INERTIAL}
          <joint name="joint_2" axis="0 0 1" range="-3.14 3.14"/>
          <body name="link_3" pos="-0.399756 -0.013969 0">
            {_INERTIAL}
            <joint name="joint_3" axis="0 0 1" range="-2.79 2.79"/>
            <body name="link_4"
                  pos="-0.329799 -0.011524 0.135"
                  quat="0.719348 0 0 -0.69465">
              {_INERTIAL}
              <joint name="joint_4" axis="0 0 1" range="-6.28 6.28"/>
              <body name="link_5" pos="0 -0.12 0" quat="0.707105 0.707108 0 0">
                {_INERTIAL}
                <joint name="joint_5" axis="0 0 1" range="-6.28 6.28"/>
                <body name="link_6" pos="0 0.088328 0" quat="0.707105 -0.707108 0 0">
                  {_INERTIAL}
                  <joint name="joint_6" axis="0 0 1" range="-6.28 6.28"/>
                  <site name="flange" pos="0 0 0" size="0.01"/>
                </body>
              </body>
            </body>
          </body>
        </body>
      </body>
    </body>
  </worldbody>
</mujoco>
"""
