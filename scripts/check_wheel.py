"""Check the installed wheel, not the source tree. Run from outside the repo."""

import importlib.metadata
import importlib.resources
import sys
from pathlib import Path

import mujoco
import numpy as np

import mujoco_robot_kit
from mujoco_robot_kit.robots.dobot.nova5 import Nova5


def check_nova5() -> None:
    """Load the shipped model and config, then plan a straight move."""
    arm = Nova5()
    model = mujoco.MjModel.from_xml_path(str(arm.model_path))
    data = mujoco.MjData(model)
    arm.bind(model, data)
    arm.reset()
    pos, _ = arm.chain.forward(arm.q)
    arm.move_l(pos + np.array([0.0, 0.0, -0.15]))
    print(f"OK: Nova5 loaded, flange at {np.round(pos, 3)}")


def main() -> None:
    location = Path(mujoco_robot_kit.__file__).resolve()
    if "site-packages" not in location.parts:
        raise SystemExit(f"Not imported from an installed wheel: {location}")

    if not (importlib.resources.files("mujoco_robot_kit") / "py.typed").is_file():
        raise SystemExit("py.typed is missing from the wheel")

    version = importlib.metadata.version("mujoco-robot-kit")
    print(f"OK: mujoco-robot-kit {version} on Python {sys.version.split()[0]}")
    print(f"Imported from: {location}")

    check_nova5()


if __name__ == "__main__":
    main()
