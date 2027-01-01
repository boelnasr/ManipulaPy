#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""
ManipulaPy Native URDF Parser

A modern, optimized URDF parser built specifically for ManipulaPy.
Tailored for robotics kinematics and dynamics workflows without a legacy
external URDF parser dependency.

Features:
    - Zero external URDF dependencies (only numpy required for core)
    - NumPy 2.0+ compatible
    - Direct SerialManipulator/ManipulatorDynamics conversion
    - Optional visualization (lazy-loaded; needs trimesh and pyglet<2)
    - Xacro macro expansion support

Example:
    >>> from ManipulaPy.urdf import URDF
    >>> robot = URDF.load("robot.urdf")
    >>> manipulator = robot.to_serial_manipulator()
    >>> robot.show()

Copyright (c) 2025 Mohamed Aboelnasr
"""

from .core import URDF
from .modifiers import URDFModifier, load_calibration, save_calibration
from .resolver import PackageResolver
from .scene import RobotInstance, Scene
from .types import (  # Transmission types
    Actuator,
    Box,
    Collision,
    Cylinder,
    Inertial,
    Joint,
    JointDynamics,
    JointLimit,
    JointMimic,
    JointType,
    Link,
    Material,
    Mesh,
    Origin,
    Sphere,
    Transmission,
    TransmissionJoint,
    Visual,
)
from .validation import (
    PhysicsValidationResult,
    URDFValidator,
    ValidationIssue,
    ValidationResult,
    ValidationSeverity,
    validate_physics,
    validate_urdf,
)

__all__ = [
    # Main class
    "URDF",
    # Path resolution
    "PackageResolver",
    # Validation
    "URDFValidator",
    "PhysicsValidationResult",
    "validate_physics",
    "ValidationResult",
    "ValidationIssue",
    "ValidationSeverity",
    "validate_urdf",
    # Scene/Multi-robot
    "Scene",
    "RobotInstance",
    # Data types
    "Link",
    "Joint",
    "JointType",
    "Inertial",
    "Visual",
    "Collision",
    "Origin",
    "JointLimit",
    "JointDynamics",
    "JointMimic",
    "Material",
    "Box",
    "Cylinder",
    "Sphere",
    "Mesh",
    # Transmission types
    "Transmission",
    "TransmissionJoint",
    "Actuator",
    # Modifiers
    "URDFModifier",
    "load_calibration",
    "save_calibration",
]

__version__ = "1.5.3"
