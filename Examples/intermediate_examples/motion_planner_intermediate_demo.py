#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""
Intermediate Motion Planner Demo - ManipulaPy

A planar two-link arm moves past a round obstacle that blocks the straight
joint-space line. The demo supplies the validity check, calls
``ManipulaPy.motion_planner.plan_motion`` and plots the result.

The check enlarges the obstacle by the most any point of the arm can move within
half a ``max_joint_step``, so that nothing is hit between two checks either.

Copyright (c) 2025 Mohamed Aboelnasr
Licensed under the GNU Affero General Public License v3.0 or later (AGPL-3.0-or-later)
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from ManipulaPy.motion_planner import plan_motion

LINK = 0.5  # m, both links
CENTRE = np.array([0.75, 0.0])  # m, obstacle
RADIUS = 0.1  # m
MAX_JOINT_STEP = 0.05  # rad
MARGIN = MAX_JOINT_STEP / 2 * (2 * LINK) + MAX_JOINT_STEP / 2 * LINK  # m
START = np.array([-1.0, 0.0])  # rad
GOAL = np.array([1.0, 0.0])  # rad
OUTPUT = Path(__file__).resolve().with_suffix(".png")


def arm_points(q: np.ndarray) -> np.ndarray:
    """Base, elbow and tip of the arm at joint angles ``q`` (rad), (3, 2) in m."""
    angles = np.cumsum(q)
    links = LINK * np.column_stack([np.cos(angles), np.sin(angles)])
    return np.vstack([np.zeros(2), np.cumsum(links, axis=0)])


def clearance(q: np.ndarray) -> float:
    """Distance from the arm to the obstacle's surface, m."""
    points = arm_points(q)
    distances = []
    for a, b in zip(points, points[1:]):
        along = np.clip((CENTRE - a) @ (b - a) / LINK**2, 0.0, 1.0)
        distances.append(np.linalg.norm(CENTRE - a - along * (b - a)))
    return min(distances) - RADIUS


def main() -> None:
    checks = 0

    def is_valid(q: np.ndarray) -> bool:
        nonlocal checks
        checks += 1
        return clearance(q) > MARGIN

    plan = plan_motion(
        START,
        GOAL,
        is_valid,
        joint_limits=[(-np.pi, np.pi), (-2.8, 2.8)],
        velocity_limits=np.array([2.0, 2.0]),
        acceleration_limits=np.array([4.0, 4.0]),
        max_joint_step=MAX_JOINT_STEP,
        seed=0,
    )
    print(f"Duration: {plan.times[-1]:.2f} s")
    print(f"Validity checks: {checks}")

    figure, (scene, joints) = plt.subplots(1, 2, figsize=(11, 4.5))
    for q in plan.positions[:: max(1, len(plan.times) // 25)]:
        scene.plot(*arm_points(q).T, color="tab:blue", alpha=0.35)
    scene.plot(*arm_points(START).T, color="tab:green", label="start")
    scene.plot(*arm_points(GOAL).T, color="tab:red", label="goal")
    scene.add_patch(plt.Circle(CENTRE, RADIUS, color="gray"))
    scene.set(title="Workspace", xlabel="x [m]", ylabel="y [m]", aspect="equal")
    scene.legend()
    joints.plot(plan.times, plan.positions, label=["q1", "q2"])
    joints.set(title="Joint angles", xlabel="time [s]", ylabel="angle [rad]")
    joints.legend()
    figure.tight_layout()
    figure.savefig(OUTPUT, dpi=120)
    plt.close(figure)
    print(f"Plot saved to {OUTPUT}")


if __name__ == "__main__":
    main()
