#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Bind single-axis URDF joints to the indices assigned by PyBullet."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from math import inf
from typing import TYPE_CHECKING, Any

from ManipulaPy.urdf.types import JointType

if TYPE_CHECKING:
    from ManipulaPy.urdf import URDF


@dataclass(frozen=True)
class JointMapping:
    """Names, PyBullet indices and URDF limits in the same command order.

    Continuous joints and joints without limits have unbounded positions.
    A missing effort or velocity limit is represented by zero, as in JointLimit.
    """

    joint_names: tuple[str, ...]
    indices: tuple[int, ...]
    position_limits: tuple[tuple[float, float], ...]
    effort_limits: tuple[float, ...]
    velocity_limits: tuple[float, ...]

    @classmethod
    def from_urdf(
        cls,
        robot: URDF,
        joint_names: Sequence[str] | None = None,
        strict: bool = False,
    ) -> JointMapping:
        """Validate command order before loading a body. Indices stay empty."""
        moving = {}
        for joint in robot.joints:
            if joint.joint_type == JointType.FIXED:
                continue
            if not joint.name or joint.name in moving:
                raise ValueError(f"Empty or duplicate URDF joint name: {joint.name!r}")
            if strict and joint.is_mimic:
                raise ValueError(
                    f"Strict simulation cannot drive mimic joint {joint.name!r}"
                )
            if joint.joint_type not in (
                JointType.REVOLUTE,
                JointType.CONTINUOUS,
                JointType.PRISMATIC,
            ):
                raise ValueError(
                    f"Unsupported {joint.joint_type.value} joint {joint.name!r}"
                )
            moving[joint.name] = joint

        if joint_names is None:
            order = tuple(moving)
        else:
            if isinstance(joint_names, (str, bytes)) or not isinstance(
                joint_names, Sequence
            ):
                raise ValueError("joint_names must be an ordered sequence of names")
            order = tuple(joint_names)
            if not all(isinstance(name, str) for name in order):
                raise ValueError("joint_names must contain only strings")
            requested = set(order)
            if len(requested) != len(order):
                raise ValueError("Duplicate entries in joint_names")
            if requested != moving.keys():
                raise ValueError(
                    "joint_names must list every moving joint once. "
                    f"Missing {sorted(moving.keys() - requested)}, "
                    f"unexpected {sorted(requested - moving.keys())}"
                )
        joints = [moving[name] for name in order]
        return cls(
            joint_names=order,
            indices=(),
            position_limits=tuple(
                (
                    (-inf, inf)
                    if j.joint_type == JointType.CONTINUOUS or j.limit is None
                    else j.limit.range
                )
                for j in joints
            ),
            effort_limits=tuple(j.limit.effort if j.limit else 0.0 for j in joints),
            velocity_limits=tuple(j.limit.velocity if j.limit else 0.0 for j in joints),
        )

    @classmethod
    def bind(
        cls,
        robot: URDF,
        p: Any,
        robot_id: int,
        *,
        joint_names: Sequence[str] | None = None,
        strict: bool = False,
        physics_client: int | None = None,
    ) -> JointMapping:
        """Check the moving joints and bind commands by name.

        Strict mode defaults to URDF declaration order. Legacy mode defaults
        to PyBullet order and treats mimic joints as independent motors.
        An explicit order must include each moving joint once.
        """
        mapping = cls.from_urdf(robot, joint_names, strict)
        joints = robot.joint_map
        kwargs = {} if physics_client is None else {"physicsClientId": physics_client}
        indices = {}
        seen = set()
        for index in range(p.getNumJoints(robot_id, **kwargs)):
            info = p.getJointInfo(robot_id, index, **kwargs)
            name, kind = info[1:3]
            if isinstance(name, bytes):
                name = name.decode("utf-8")
            if not isinstance(name, str) or not name or name in seen:
                raise ValueError(f"Empty or duplicate PyBullet joint name: {name!r}")
            seen.add(name)
            if kind == p.JOINT_FIXED:
                continue
            if name not in joints or not joints[name].is_actuated:
                raise ValueError(f"Unexpected moving PyBullet joint {name!r}")
            joint_type = joints[name].joint_type
            if joint_type in (JointType.REVOLUTE, JointType.CONTINUOUS):
                expected = p.JOINT_REVOLUTE
            else:
                expected = p.JOINT_PRISMATIC
            if kind != expected:
                raise ValueError(
                    f"Joint {name!r} type mismatch: URDF {joint_type.value}, PyBullet {kind}"
                )
            indices[name] = index

        missing = set(mapping.joint_names) - indices.keys()
        if missing:
            raise ValueError(f"Missing moving joints in PyBullet: {sorted(missing)}")
        if joint_names is None and not strict and tuple(indices) != mapping.joint_names:
            mapping = cls.from_urdf(robot, tuple(indices))
        return replace(
            mapping, indices=tuple(indices[name] for name in mapping.joint_names)
        )
