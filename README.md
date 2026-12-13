# mujoco-robot-kit

Unofficial Python toolkit for building and simulating robot work cells in
[MuJoCo](https://mujoco.org). Robots, grippers and extra axes are
self-contained components that can be placed in a scene several at a time
without name conflicts. Scenes and tasks stay outside the package.

## Status

Alpha. Version 0.1.0a1 is a placeholder release that reserves the package
name and tests the publishing pipeline. It contains no robots yet. The first
planned robot is the Dobot Nova 5. The API will change.

## Not affiliated

This project is unofficial. It is not affiliated with, endorsed by or
sponsored by Google DeepMind or Dobot. MuJoCo is developed by Google
DeepMind. Dobot and robot model names are trademarks of their owners and are
used only to say which hardware a component models.

## How this differs from mujoco_robot

The existing `mujoco_robot` package wraps one robot model in a single control
object, with an API modelled on `pybullet_robot`. `mujoco-robot-kit` targets
work cells instead: several robots, grippers and extra axes share one world,
each under its own name prefix, and a station owns the physics. It is a
separate project with no code in common.

## Install

    pip install mujoco-robot-kit

## License

MIT. See [LICENSE](https://github.com/bonnybabukachappilly/mujoco_robot_kit/blob/stable/LICENSE).
