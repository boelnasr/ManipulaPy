#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Check an installation of the ManipulaPy wheel and the manipulapy-meshes wheel.

Run it with the interpreter that has the wheels installed, from outside the
checkout:

    python check_mesh_install.py --without    # only ManipulaPy is installed
    python check_mesh_install.py              # both are installed
"""

import sys
from importlib.metadata import files
from pathlib import Path

import numpy as np

import ManipulaPy
from ManipulaPy.collision import CollisionModel
from ManipulaPy.ManipulaPy_data import ROBOT_DATABASE, get_robot_urdf
from ManipulaPy.potential_field import CollisionChecker
from ManipulaPy.urdf import URDF

EXTRA = 'pip install "ManipulaPy[meshes]"'
# UR5 in self-collision, as in tests/test_collision_checker_geometry.py (rad).
COLLIDING = [-3.6, 1.8, 1.9, 5.8, -4.4, -0.2]


def check_without_meshes() -> None:
    path = get_robot_urdf("ur5")
    joints = URDF.load(path, load_meshes=False).actuated_joint_names
    for check in (lambda: CollisionModel(path, joints), lambda: CollisionChecker(path)):
        try:
            check()
        except ValueError as error:
            assert EXTRA in str(error), error
        else:
            raise AssertionError("a UR5 without meshes was not refused")
    print("without the meshes: the messages name the extra")


def check_with_meshes() -> None:
    main, meshes = (
        {str(f) for f in files(name) if ".dist-info/" not in str(f)}
        for name in ("ManipulaPy", "manipulapy-meshes")
    )
    assert not main & meshes, f"files in both wheels: {sorted(main & meshes)}"

    for name in sorted(ROBOT_DATABASE):
        path = get_robot_urdf(name)
        robot = URDF.load(path, load_meshes=False)
        shapes = [s for link in robot.links for s in link.visuals + link.collisions]
        names = [getattr(s.geometry, "filename", None) for s in shapes]
        missing = [
            n for n in names if n and not (Path(n).is_absolute() and Path(n).is_file())
        ]
        assert not missing, f"{name}: {missing}"
        CollisionModel(path, robot.actuated_joint_names)

    checker = CollisionChecker(get_robot_urdf("ur5"))
    middle = np.array(checker.robot.joint_limits, dtype=float).mean(axis=1)
    assert checker.check_collision(middle) is False
    assert checker.check_collision(COLLIDING) is True
    print(f"with the meshes: {len(ROBOT_DATABASE)} robots load, UR5 collision found")


if __name__ == "__main__":
    # The checkout has the meshes: it must not be what is tested.
    assert "site-packages" in ManipulaPy.__file__, ManipulaPy.__file__
    check_without_meshes() if "--without" in sys.argv else check_with_meshes()
