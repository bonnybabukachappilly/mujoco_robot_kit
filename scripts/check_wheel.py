"""Check the installed wheel, not the source tree. Run from outside the repo."""

import importlib.metadata
import importlib.resources
import sys
from pathlib import Path

import mujoco_robot_kit


def main() -> None:
    location = Path(mujoco_robot_kit.__file__).resolve()
    if "site-packages" not in location.parts:
        raise SystemExit(f"Not imported from an installed wheel: {location}")

    if not (importlib.resources.files("mujoco_robot_kit") / "py.typed").is_file():
        raise SystemExit("py.typed is missing from the wheel")

    version = importlib.metadata.version("mujoco-robot-kit")
    print(f"OK: mujoco-robot-kit {version} on Python {sys.version.split()[0]}")
    print(f"Imported from: {location}")


if __name__ == "__main__":
    main()
