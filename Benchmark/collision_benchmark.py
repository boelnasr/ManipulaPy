#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""
Time per check of CollisionModel.is_valid on a bundled robot - ManipulaPy

Random poses inside the joint limits, alone and with five boxes. Wall-clock
times depend on the machine and on what else it is doing.

Usage: python Benchmark/collision_benchmark.py [urdf] [--poses N]

Copyright (c) 2025 Mohamed Aboelnasr
Licensed under the GNU Affero General Public License v3.0 or later (AGPL-3.0-or-later)
"""

import argparse
import time
from pathlib import Path

import numpy as np

from ManipulaPy.collision import Box, CollisionModel
from ManipulaPy.urdf import URDF

PANDA = (
    Path(__file__).resolve().parents[1]
    / "ManipulaPy"
    / "ManipulaPy_data"
    / "franka_panda"
    / "panda.urdf"
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("urdf", nargs="?", default=PANDA)
    parser.add_argument("--poses", type=int, default=2000)
    args = parser.parse_args()

    urdf = URDF.load(args.urdf)
    limits = np.array(urdf.joint_limits)
    # Boxes first, so that they do not depend on the number of poses.
    rng = np.random.default_rng(0)
    boxes = []
    for i in range(5):
        pose = np.eye(4)
        pose[:3, 3] = rng.uniform(-0.8, 0.8, 3)  # m
        boxes.append(Box((0.2, 0.2, 0.2), pose, f"box{i}"))
    poses = rng.uniform(limits[:, 0], limits[:, 1], (args.poses, len(limits)))

    for label, obstacles, margin in (
        ("self", [], 0.0),
        ("self + 5 boxes", boxes, 0.01),
    ):
        model = CollisionModel(
            urdf, urdf.actuated_joint_names, obstacles=obstacles, margin=margin
        )
        start = time.perf_counter()
        free = sum(model.is_valid(q) for q in poses)
        elapsed = time.perf_counter() - start
        print(
            f"{label}: {1000 * elapsed / args.poses:.3f} ms per check, "
            f"{free / args.poses:.0%} of poses free"
        )


if __name__ == "__main__":
    main()
