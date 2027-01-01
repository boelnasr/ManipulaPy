#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""
URDF Validation Module

Validates URDF structure for cycles, multiple roots, disconnected links,
and other common issues.

Copyright (c) 2025 Mohamed Aboelnasr
"""

import logging
from dataclasses import asdict, dataclass, field
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING, Dict, Iterable, List, Optional, Set, Tuple

import numpy as np

from .resolver import MESH_HINT

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from .core import URDF
    from .types import Collision, Inertial, Joint, Link, Transmission

# Allow 0.1% for rounding. A discrepancy in published data is still worth
# reporting to the caller, even when the file matches the vendor's model.
_INERTIA_TOLERANCE = 1.001

# Plausibility limits. The ranges are those of the bundled robots.
# Link geometry (at most 1.2 m) or a joint offset (at most 0.95 m) of this size
# is taken to be in millimetres.
_UNIT_LENGTH = 10.0  # m
# All bundled centres of mass lie inside the bounding box of the collision
# geometry. Allow half its diagonal outside, and 20 mm for very small parts.
_COM_REACH = 0.5
_COM_FLOOR = 0.02  # m
# Largest principal moment over m r^2, r being half the diagonal of that box.
# 1 is the physical maximum if all mass lies in the box. Bundled values are 0.027
# to 0.66, except two published iiwa 14 tensors at 0.0024 and 5.0.
_MIN_INERTIA_RATIO = 0.01
_MAX_INERTIA_RATIO = 2.0


def invalid_inertial(inertial: "Inertial") -> Optional[str]:
    """Say why no dynamics can be computed from ``inertial``, or return None."""
    origin = inertial.origin
    if origin.xyz.shape != (3,) or origin.rpy.shape != (3,):
        return "inertial origin must have three xyz and three rpy components"
    if inertial.inertia.shape != (3, 3):
        return "inertia must be a 3x3 matrix"
    values = [inertial.mass, *origin.xyz, *origin.rpy, *inertial.inertia.flat]
    if not np.isfinite(values).all():
        return "mass, centre of mass or inertia is not a finite number"
    if inertial.mass < 0:
        return f"mass is negative ({inertial.mass:g} kg)"
    if not np.allclose(inertial.inertia, inertial.inertia.T, atol=1e-12):
        return "inertia tensor must be symmetric"
    return None


def _inertia_problem(inertial: "Inertial") -> Optional[Tuple[str, str]]:
    """Classify a finite inertia tensor, allowing empty massless frames."""
    if not inertial.inertia.any():
        if inertial.mass > 0:
            return "missing_inertia", "Missing or zero inertia tensor for positive mass"
        return None
    a, b, c = np.linalg.eigvalsh(inertial.inertia)
    if a <= 0:
        return "nonpositive_inertia", f"Nonpositive principal moment ({a:g} kg m^2)"
    if c > _INERTIA_TOLERANCE * (a + b):
        return "inertia_triangle", (
            f"Inertia violates the triangle inequality ({c:g} > {a:g} + {b:g} kg m^2)"
        )
    return None


def impossible_inertia(inertial: "Inertial") -> bool:
    """Check a finite tensor for missing or nonphysical principal moments."""
    return _inertia_problem(inertial) is not None


def moving_bodies(
    links: Dict[str, "Link"], joints: Iterable["Joint"], moving: Iterable["Joint"]
) -> Dict[str, List["Link"]]:
    """Links that have an inertial and move as one body, per ``moving`` joint.

    Args:
        links: Link name -> Link.
        joints: All joints of the robot.
        moving: The joints whose bodies are wanted.

    Returns:
        Child link name of each moving joint -> the links with an inertial
        among that child and the links fixed below it.
    """
    return {
        child: [links[n] for n in names if n in links and links[n].inertial is not None]
        for child, names in _body_names(joints, moving).items()
    }


def _body_names(
    joints: Iterable["Joint"], moving: Iterable["Joint"]
) -> Dict[str, List[str]]:
    """Include all fixed descendants, even intermediate massless frames."""
    from .types import JointType

    fixed: Dict[str, List[str]] = {}
    for joint in joints:
        if joint.joint_type == JointType.FIXED:
            fixed.setdefault(joint.parent, []).append(joint.child)
    bodies = {}
    for joint in moving:
        names = [joint.child]
        for name in names:  # grows while it runs
            names += [n for n in fixed.get(name, []) if n not in names]
        bodies[joint.child] = names
    return bodies


class ValidationSeverity(Enum):
    """Severity levels for validation issues."""

    ERROR = "error"  # Invalid URDF, will fail to use
    WARNING = "warning"  # May cause unexpected behavior
    INFO = "info"  # Informational, not an issue


@dataclass
class ValidationIssue:
    """A validation issue found in the URDF."""

    severity: ValidationSeverity
    message: str
    element_type: str = ""  # "link", "joint", "transmission"
    element_name: str = ""  # Name of the problematic element
    code: str = ""
    remediation: str = ""
    affects: Tuple[str, ...] = ()

    def __str__(self) -> str:
        """Return a single-line issue summary."""
        location = (
            f" in {self.element_type} '{self.element_name}'"
            if self.element_name
            else ""
        )
        return f"[{self.severity.value.upper()}]{location}: {self.message}"


@dataclass
class ValidationResult:
    """Result of URDF validation."""

    valid: bool = True
    issues: List[ValidationIssue] = field(default_factory=list)

    def add_issue(
        self,
        severity: ValidationSeverity,
        message: str,
        element_type: str = "",
        element_name: str = "",
        *,
        code: str = "",
        remediation: str = "",
        affects: Tuple[str, ...] = (),
    ) -> None:
        """Add a validation issue."""
        issue = ValidationIssue(
            severity=severity,
            message=message,
            element_type=element_type,
            element_name=element_name,
            code=code,
            remediation=remediation,
            affects=affects,
        )
        self.issues.append(issue)

        if severity == ValidationSeverity.ERROR:
            self.valid = False

    @property
    def errors(self) -> List[ValidationIssue]:
        """Get all error-level issues."""
        return [i for i in self.issues if i.severity == ValidationSeverity.ERROR]

    @property
    def warnings(self) -> List[ValidationIssue]:
        """Get all warning-level issues."""
        return [i for i in self.issues if i.severity == ValidationSeverity.WARNING]

    def __str__(self) -> str:
        """Return a human-readable validation report."""
        if not self.issues:
            return "URDF is valid"

        lines = [
            f"URDF validation {'FAILED' if not self.valid else 'passed with warnings'}:"
        ]
        for issue in self.issues:
            lines.append(f"  {issue}")
        return "\n".join(lines)


class URDFValidator:
    """
    Validates URDF structure and semantics.

    Checks for:
    - Cycles in the kinematic tree
    - Multiple root links
    - Disconnected links
    - Missing link/joint references
    - Invalid joint configurations
    - Missing required elements
    - Missing, invalid or physically impossible mass data

    Example:
        >>> validator = URDFValidator()
        >>> result = validator.validate(urdf)
        >>> if not result.valid:
        ...     print(result)
    """

    def validate(
        self,
        links: Dict[str, object],
        joints: Dict[str, object],
        transmissions: Optional[Dict[str, object]] = None,
    ) -> ValidationResult:
        """
        Validate URDF structure.

        Args:
            links: Dictionary of link name -> Link
            joints: Dictionary of joint name -> Joint
            transmissions: Optional dictionary of transmission name -> Transmission

        Returns:
            ValidationResult with all issues found
        """
        result = ValidationResult()

        # Check for empty URDF
        if not links:
            result.add_issue(
                ValidationSeverity.ERROR,
                "URDF has no links",
            )
            return result

        # Build parent-child graph
        child_to_parent: Dict[str, str] = {}  # child_link -> parent_link
        parent_to_children: Dict[str, List[str]] = {}  # parent_link -> [child_links]

        for joint_name, joint in joints.items():
            parent = joint.parent
            child = joint.child

            # Check for missing links
            if parent not in links:
                result.add_issue(
                    ValidationSeverity.ERROR,
                    f"Parent link '{parent}' not found",
                    "joint",
                    joint_name,
                )

            if child not in links:
                result.add_issue(
                    ValidationSeverity.ERROR,
                    f"Child link '{child}' not found",
                    "joint",
                    joint_name,
                )

            # Check for multiple parents
            if child in child_to_parent:
                result.add_issue(
                    ValidationSeverity.ERROR,
                    f"Link '{child}' has multiple parents: "
                    f"'{child_to_parent[child]}' and '{parent}'",
                    "joint",
                    joint_name,
                )
            else:
                child_to_parent[child] = parent

            # Build parent-to-children map
            if parent not in parent_to_children:
                parent_to_children[parent] = []
            parent_to_children[parent].append(child)

        # Find root links (links that are not children of any joint)
        all_children = set(child_to_parent.keys())
        root_links = [name for name in links.keys() if name not in all_children]

        if not root_links:
            result.add_issue(
                ValidationSeverity.ERROR,
                "No root link found - possible cycle in kinematic tree",
            )
        elif len(root_links) > 1:
            result.add_issue(
                ValidationSeverity.WARNING,
                f"Multiple root links found: {root_links}. "
                "Only the first will be used for kinematics.",
            )

        # Check for disconnected links
        if root_links:
            reachable = self._find_reachable_links(root_links[0], parent_to_children)
            disconnected = set(links.keys()) - reachable

            if disconnected:
                result.add_issue(
                    ValidationSeverity.WARNING,
                    f"Disconnected links found: {sorted(disconnected)}",
                )

        # Check for cycles
        cycle = self._detect_cycle(links.keys(), child_to_parent)
        if cycle:
            result.add_issue(
                ValidationSeverity.ERROR,
                f"Cycle detected in kinematic tree: {' -> '.join(cycle)}",
            )

        # Validate joints
        for joint_name, joint in joints.items():
            self._validate_joint(joint, joint_name, result)

        self._validate_inertials(links, joints, result)

        # Validate transmissions
        if transmissions:
            for trans_name, trans in transmissions.items():
                self._validate_transmission(trans, trans_name, joints, result)

        return result

    def _find_reachable_links(
        self,
        root: str,
        parent_to_children: Dict[str, List[str]],
    ) -> Set[str]:
        """Find all links reachable from the root via DFS."""
        reachable = set()
        stack = [root]

        while stack:
            link = stack.pop()
            if link in reachable:
                continue
            reachable.add(link)
            stack.extend(parent_to_children.get(link, []))

        return reachable

    def _detect_cycle(
        self,
        links: List[str],
        child_to_parent: Dict[str, str],
    ) -> Optional[List[str]]:
        """
        Detect cycles in the kinematic tree.

        Returns the cycle path if found, None otherwise.
        """
        # For each link, trace back to root and check for revisits
        for start_link in links:
            visited = set()
            path = []
            current = start_link

            while current:
                if current in visited:
                    # Found cycle - extract the cycle portion
                    cycle_start = path.index(current)
                    return path[cycle_start:] + [current]

                visited.add(current)
                path.append(current)
                current = child_to_parent.get(current)

        return None

    def _validate_inertials(
        self,
        links: Dict[str, "Link"],
        joints: Dict[str, "Joint"],
        result: ValidationResult,
    ) -> None:
        """Validate masses and inertias."""
        from .types import JointType

        for name, link in links.items():
            if link.inertial is None:
                continue
            problem = invalid_inertial(link.inertial)
            if problem:
                result.add_issue(
                    ValidationSeverity.ERROR, f"Link '{name}': {problem}", "link", name
                )
            elif impossible_inertia(link.inertial):
                result.add_issue(
                    ValidationSeverity.WARNING,
                    f"Link '{name}': no rigid body can have this inertia",
                    "link",
                    name,
                )

        moving = [j for j in joints.values() if j.joint_type != JointType.FIXED]
        for name, body in moving_bodies(links, joints.values(), moving).items():
            if all(link.inertial.mass == 0 for link in body):
                result.add_issue(
                    ValidationSeverity.WARNING,
                    f"Moving link '{name}' has no mass",
                    "link",
                    name,
                )

    def _validate_joint(
        self,
        joint: "Joint",
        joint_name: str,
        result: ValidationResult,
    ) -> None:
        """Validate individual joint."""
        # Check axis normalization
        from .types import JointType

        axis_norm = np.linalg.norm(joint.axis)
        if abs(axis_norm - 1.0) > 1e-6:
            result.add_issue(
                ValidationSeverity.WARNING,
                f"Joint axis not normalized (norm={axis_norm:.6f})",
                "joint",
                joint_name,
            )

        # Check limits for revolute/prismatic joints
        if joint.joint_type in (JointType.REVOLUTE, JointType.PRISMATIC):
            if joint.limit is None:
                result.add_issue(
                    ValidationSeverity.WARNING,
                    f"Joint has no limits defined",
                    "joint",
                    joint_name,
                )
            elif joint.limit.lower >= joint.limit.upper:
                result.add_issue(
                    ValidationSeverity.WARNING,
                    f"Joint limits invalid: lower ({joint.limit.lower}) >= upper ({joint.limit.upper})",
                    "joint",
                    joint_name,
                )

        # Check mimic joint reference
        if joint.mimic is not None:
            if not joint.mimic.joint:
                result.add_issue(
                    ValidationSeverity.ERROR,
                    "Mimic joint reference is empty",
                    "joint",
                    joint_name,
                )

    def _validate_transmission(
        self,
        trans: "Transmission",
        trans_name: str,
        joints: Dict[str, object],
        result: ValidationResult,
    ) -> None:
        """Validate transmission."""
        if not trans.joints:
            result.add_issue(
                ValidationSeverity.WARNING,
                "Transmission has no joints",
                "transmission",
                trans_name,
            )

        if not trans.actuators:
            result.add_issue(
                ValidationSeverity.WARNING,
                "Transmission has no actuators",
                "transmission",
                trans_name,
            )

        # Check joint references
        for trans_joint in trans.joints:
            if trans_joint.name not in joints:
                result.add_issue(
                    ValidationSeverity.WARNING,
                    f"Transmission references unknown joint '{trans_joint.name}'",
                    "transmission",
                    trans_name,
                )


def validate_urdf(urdf: "URDF") -> ValidationResult:
    """
    Convenience function to validate a URDF object.

    Args:
        urdf: URDF object to validate

    Returns:
        ValidationResult
    """
    validator = URDFValidator()
    return validator.validate(
        links=urdf._links,
        joints=urdf._joints,
        transmissions=getattr(urdf, "_transmissions", None),
    )


_ALL = ("kinematics", "dynamics", "simulation")
_DYNAMICS = ("dynamics", "simulation")
_SIMULATION = ("simulation",)
_COLLISION_CODES = {
    "missing_collision",
    "invalid_collision",
    "missing_collision_mesh",
    "unusable_collision_mesh",
}


@dataclass
class PhysicsValidationResult(ValidationResult):
    """Physics checks on a parsed robot. Warnings are advisory, errors fail checks."""

    robot: str = ""
    total_mass: Optional[float] = None
    expected_mass: Optional[float] = None
    mass_tolerance: float = 0.1

    @property
    def dynamics_errors(self) -> List[ValidationIssue]:
        """Errors that prevent strict dynamics construction."""
        return [issue for issue in self.errors if "dynamics" in issue.affects]

    @property
    def dynamics_valid(self) -> bool:
        """Whether the dynamics checks found no errors."""
        return not self.dynamics_errors

    @property
    def collision_issues(self) -> List[ValidationIssue]:
        """Coverage gaps and unusable shapes, independent of mass properties."""
        return [i for i in self.issues if i.code in _COLLISION_CODES]

    @property
    def simulation_errors(self) -> List[ValidationIssue]:
        """Strict simulation also requires collision coverage and a single tree."""
        return [
            i
            for i in self.issues
            if "simulation" in i.affects
            and (
                i.severity == ValidationSeverity.ERROR
                or i.code in {"missing_collision", "multiple_roots"}
            )
        ]

    @property
    def checks(self) -> Dict[str, str]:
        """Worst severity per application."""
        statuses = {}
        for area in _ALL:
            if any(area in i.affects for i in self.errors):
                statuses[area] = "FAIL"
            elif any(area in i.affects for i in self.warnings):
                statuses[area] = "WARNING"
            else:
                statuses[area] = "PASS"
        return statuses

    def to_dict(self) -> dict:
        """Return JSON-compatible data, with mass in kilograms."""
        return {
            "robot": self.robot,
            "valid": self.valid,
            "total_mass": self.total_mass,
            "expected_mass": self.expected_mass,
            "mass_tolerance": self.mass_tolerance,
            "checks": self.checks,
            "issues": [
                {**asdict(i), "severity": i.severity.value, "affects": list(i.affects)}
                for i in self.issues
            ],
        }

    def __str__(self) -> str:
        """Show issues, suggested actions, and a summary by application."""
        mass = f"{self.total_mass:g} kg" if self.total_mass is not None else "unknown"
        lines = [f"URDF physics validation for {self.robot} (total mass {mass})"]
        for issue in self.issues:
            lines.append(f"{issue}  {issue.remediation}")
        lines.extend(f"{k.capitalize():<12} {v}" for k, v in self.checks.items())
        return "\n".join(lines)


def _check_link(link: "Link", report: PhysicsValidationResult) -> None:
    """Check mass properties without assigning a mass to empty frames."""
    data = link.inertial
    if data is None:
        return
    invalid = invalid_inertial(data)
    if invalid:
        report.add_issue(
            ValidationSeverity.ERROR,
            invalid,
            "link",
            link.name,
            code="invalid_inertial",
            affects=_DYNAMICS,
            remediation="Supply finite mass properties, nonnegative mass and a symmetric 3x3 inertia.",
        )
        return
    problem = _inertia_problem(data)
    if problem:
        code, message = problem
        report.add_issue(
            ValidationSeverity.ERROR,
            message,
            "link",
            link.name,
            code=code,
            affects=_DYNAMICS,
            remediation="Check the inertia about the centre of mass in kg m^2.",
        )
    elif data.mass == 0 and data.inertia.any():
        report.add_issue(
            ValidationSeverity.WARNING,
            "Zero mass with nonzero inertia",
            "link",
            link.name,
            code="massless_inertia",
            affects=_DYNAMICS,
            remediation="Check the link mass or use zero inertia for an empty frame.",
        )
    elif (
        data.mass == 1
        and not data.origin.xyz.any()
        and np.array_equal(data.inertia, np.eye(3))
    ):
        report.add_issue(
            ValidationSeverity.WARNING,
            "Possible placeholder mass (1 kg) and identity inertia at the link origin",
            "link",
            link.name,
            code="placeholder_inertial",
            affects=_DYNAMICS,
            remediation="Compare with measured or CAD mass properties.",
        )


def _check_joint(
    joint: "Joint", joints: Dict[str, "Joint"], report: PhysicsValidationResult
) -> None:
    """Check parsed axes and limits applicable to this type of joint."""
    from .types import JointType

    kind = joint.joint_type
    mimic = joint.mimic
    if mimic:
        # The source may be a mimic joint itself, if an independent joint drives it.
        source, seen = joints.get(mimic.joint), {joint.name}
        values = [mimic.multiplier, mimic.offset]
        while source is not None and source.is_mimic and source.name not in seen:
            seen.add(source.name)
            values += [source.mimic.multiplier, source.mimic.offset]
            source = joints.get(source.mimic.joint)
        if (
            source is None
            or not source.is_actuated
            or source.is_mimic
            or not np.isfinite(values).all()
        ):
            report.add_issue(
                ValidationSeverity.ERROR,
                f"Invalid mimic source {mimic.joint!r} or parameters",
                "joint",
                joint.name,
                code="invalid_mimic",
                affects=_ALL,
                remediation="Follow an independent moving joint, directly or through other mimic joints, with finite multiplier and offset.",
            )
    if (
        joint.origin.xyz.shape != (3,)
        or joint.origin.rpy.shape != (3,)
        or not np.isfinite([*joint.origin.xyz, *joint.origin.rpy]).all()
    ):
        report.add_issue(
            ValidationSeverity.ERROR,
            "Invalid joint origin",
            "joint",
            joint.name,
            code="invalid_origin",
            affects=_ALL,
            remediation="Supply three finite values each for xyz and rpy.",
        )
    elif np.linalg.norm(joint.origin.xyz) >= _UNIT_LENGTH:
        report.add_issue(
            ValidationSeverity.WARNING,
            f"Joint offset of {np.linalg.norm(joint.origin.xyz):g} m",
            "joint",
            joint.name,
            code="suspicious_units",
            affects=_ALL,
            remediation="URDF lengths are in metres. Check for millimetre values.",
        )
    if kind in (JointType.FIXED, JointType.FLOATING):
        return
    if joint.axis.shape != (3,) or not np.isclose(
        np.linalg.norm(joint.axis), 1.0, atol=1e-6, rtol=0
    ):
        report.add_issue(
            ValidationSeverity.ERROR,
            "Invalid joint axis",
            "joint",
            joint.name,
            code="invalid_axis",
            affects=_ALL,
            remediation="Supply a finite nonzero three-component unit vector.",
        )
    if kind == JointType.PLANAR:
        return
    limit = joint.limit
    if limit is None:
        report.add_issue(
            ValidationSeverity.WARNING,
            "No joint limits defined",
            "joint",
            joint.name,
            code="missing_limits",
            affects=_SIMULATION,
            remediation="Check the manufacturer's position, effort and velocity limits.",
        )
        return
    if kind != JointType.CONTINUOUS and (
        not np.isfinite([limit.lower, limit.upper]).all() or limit.lower >= limit.upper
    ):
        report.add_issue(
            ValidationSeverity.ERROR,
            "Invalid joint position limits",
            "joint",
            joint.name,
            code="invalid_limits",
            affects=("kinematics", "simulation"),
            remediation="Set finite lower and upper bounds with lower < upper.",
        )
    for field_name in ("effort", "velocity"):
        value = getattr(limit, field_name)
        if not np.isfinite(value) or value <= 0:
            report.add_issue(
                ValidationSeverity.WARNING if value == 0 else ValidationSeverity.ERROR,
                f"Invalid or missing {field_name} limit ({value:g})",
                "joint",
                joint.name,
                code=f"invalid_{field_name}",
                affects=_SIMULATION,
                remediation=f"Supply a finite positive {field_name} limit from the datasheet.",
            )


def _collision_problem(shape: "Collision") -> Optional[str]:
    """Validate shape parameters without opening mesh files."""
    from .types import Box, Cylinder, Mesh, Sphere

    if shape._parse_error:
        return shape._parse_error
    origin = shape.origin
    if (
        origin.xyz.shape != (3,)
        or origin.rpy.shape != (3,)
        or not np.isfinite([*origin.xyz, *origin.rpy]).all()
    ):
        return "Invalid collision origin"
    geometry = shape.geometry
    if isinstance(geometry, Mesh):
        scale = geometry.scale
        if not geometry.filename:
            return "Missing collision mesh filename"
        # A negative scale mirrors a mesh. Only zero collapses a dimension.
        if scale.shape != (3,) or not np.isfinite(scale).all() or (scale == 0).any():
            return "Collision mesh scale needs three finite nonzero components"
        return None
    if isinstance(geometry, Box):
        if geometry.size.shape != (3,):
            return "Collision box needs three dimensions"
        dimensions = geometry.size
    elif isinstance(geometry, Cylinder):
        dimensions = np.array([geometry.radius, geometry.length])
    elif isinstance(geometry, Sphere):
        dimensions = np.array([geometry.radius])
    else:
        return "Missing or unsupported collision geometry"
    if not np.isfinite(dimensions).all() or (dimensions <= 0).any():
        return "Collision dimensions must be finite and positive"
    return None


def _check_scales(link: "Link", report: PhysicsValidationResult) -> None:
    """Warn about mesh scales that flatten, mirror or distort a mesh."""
    from .types import Mesh

    for kind, shapes in (("visual", link.visuals), ("collision", link.collisions)):
        for shape in shapes:
            if not isinstance(shape.geometry, Mesh):
                continue
            scale = shape.geometry.scale
            values = scale.ravel().tolist()
            if len(values) == 3 and 0 < values[0] == values[1] == values[2] < np.inf:
                continue  # the usual case, without NumPy's overhead
            if scale.shape != (3,) or not np.isfinite(scale).all() or not scale.all():
                # For collision shapes this is an invalid_collision error.
                if kind == "collision":
                    continue
                problem = "zero or not finite"
            elif np.prod(scale) < 0:
                problem = "negative, which mirrors the mesh"
            elif not np.allclose(np.abs(scale), np.abs(scale[0]), atol=0):
                problem = "not uniform"
            else:
                continue
            report.add_issue(
                ValidationSeverity.WARNING,
                f"Scale '{' '.join(f'{v:g}' for v in values)}' of a {kind} mesh is "
                f"{problem}",
                "link",
                link.name,
                code="suspicious_mesh_scale",
                affects=_SIMULATION,
                remediation="Check that the scale is intended.",
            )


def _check_geometry(
    link: "Link", shapes: list, report: PhysicsValidationResult
) -> None:
    """Compare a link's size and mass data with its collision geometry."""
    from ..collision import _solid

    points = np.vstack([_solid(shape) for shape in shapes])
    low, high = points.min(0), points.max(0)

    def warn(code: str, message: str, affects: tuple, remediation: str) -> None:
        report.add_issue(
            ValidationSeverity.WARNING,
            message,
            "link",
            link.name,
            code=code,
            affects=affects,
            remediation=remediation,
        )

    if (high - low).max() >= _UNIT_LENGTH:
        warn(
            "suspicious_units",
            f"Collision geometry is {(high - low).max():g} m long",
            _ALL,
            "URDF lengths are in metres. Scale millimetre meshes by 0.001.",
        )
        return  # Mass data cannot be judged against geometry of the wrong size.
    data = link.inertial
    if data is None or invalid_inertial(data) or data.mass <= 0:
        return
    diagonal = np.linalg.norm(high - low)
    centre = data.origin.xyz
    distance = np.linalg.norm(centre - np.clip(centre, low, high))
    if distance > max(_COM_REACH * diagonal, _COM_FLOOR):
        warn(
            "com_outside_geometry",
            f"Centre of mass is {distance:.3g} m outside the collision geometry, "
            f"whose bounding box has a {diagonal:.3g} m diagonal",
            _DYNAMICS,
            "Check the inertial origin, its units and its frame.",
        )
    largest = np.linalg.eigvalsh(data.inertia)[-1]
    ratio = largest / (data.mass * (diagonal / 2) ** 2)
    if largest > 0 and not _MIN_INERTIA_RATIO <= ratio <= _MAX_INERTIA_RATIO:
        size = "large" if ratio > 1 else "small"
        warn(
            f"inertia_too_{size}",
            f"Largest moment {largest:.3g} kg m^2 is too {size} for {data.mass:g} kg "
            f"within {diagonal / 2:.3g} m: radius of gyration "
            f"{np.sqrt(largest / data.mass):.3g} m",
            _DYNAMICS,
            "Check the units, and that the inertia is about the centre of mass.",
        )


def _check_meshes(
    link: "Link", report: PhysicsValidationResult, load_collision_meshes: bool
) -> list:
    """Check resolved paths and optionally build the same hull as CollisionModel.

    Returns the collision shapes of the meshes that were loaded.
    """
    from .types import Mesh

    loaded = []
    for kind, shapes in (("visual", link.visuals), ("collision", link.collisions)):
        for shape in shapes:
            if not isinstance(shape.geometry, Mesh):
                continue
            filename = shape.geometry.filename
            # The resolver leaves refused paths and unresolved URIs unchanged.
            # Never retry those against the process working directory.
            path = Path(filename or "")
            try:
                exists = path.is_absolute() and path.is_file()
            except (OSError, ValueError):
                exists = False
            if exists and kind == "collision" and load_collision_meshes:
                from ..collision import _link_shape, _mesh_points

                try:
                    if _collision_problem(shape):
                        _mesh_points(shape.geometry, f"link {link.name!r}")
                    else:
                        loaded.append(_link_shape(link.name, shape))
                except (ValueError, OSError) as exc:
                    report.add_issue(
                        ValidationSeverity.ERROR,
                        f"Unusable collision mesh: {exc}",
                        "link",
                        link.name,
                        code="unusable_collision_mesh",
                        affects=_SIMULATION,
                        remediation="Supply a readable 3-D mesh or use a collision primitive.",
                    )
            if exists:
                continue
            report.add_issue(
                (
                    ValidationSeverity.ERROR
                    if kind == "collision"
                    else ValidationSeverity.WARNING
                ),
                f"Missing {kind} mesh {filename!r}",
                "link",
                link.name,
                code=f"missing_{kind}_mesh",
                affects=_SIMULATION,
                remediation=(
                    "Check the filename, mesh directory and package mapping. "
                    f"{MESH_HINT}"
                ),
            )
    return loaded


def _check_home_pose(
    robot: "URDF", shapes: list, report: PhysicsValidationResult
) -> None:
    """Warn about links that collide at home, as CollisionModel would see it."""
    from scipy.spatial import QhullError

    from ..collision import _blocked_home_pairs

    try:
        pairs = _blocked_home_pairs(robot, shapes)
    except (ValueError, QhullError):
        return  # nothing can be said about this robot, which is no finding
    for first, second, depth in pairs:
        report.add_issue(
            ValidationSeverity.WARNING,
            f"Links {first!r} and {second!r} collide in the home pose: a ball of "
            f"radius {depth:.3g} m fits into both collision hulls",
            "link",
            second,
            code="home_pose_collision",
            affects=_SIMULATION,
            remediation="Check the joint origins and collision shapes, or allow "
            "the pair in CollisionModel.",
        )


def validate_physics(
    robot: "URDF",
    expected_mass: Optional[float] = None,
    mass_tolerance: float = 0.1,
    check_meshes: bool = True,
    *,
    load_collision_meshes: bool = False,
    joint_names: Optional[Iterable[str]] = None,
    check_model: bool = False,
) -> PhysicsValidationResult:
    """Check a parsed robot without modifying it.

    No dynamics is constructed unless check_model is set.

    Compare the sum of specified link masses, including the base and tools, to
    an optional expected mass in kg. The tolerance is a relative fraction.
    Set check_meshes=False to avoid filesystem checks. Set load_collision_meshes
    to check convex hulls instead of only file existence. For dynamics construction,
    joint_names restricts diagnostics to selected moving bodies and their fixed
    descendants. Mass comparison always uses the entire model.

    Implausible sizes, mass data and mesh scales are warnings. Geometry from
    meshes is judged, and the home pose is checked for collisions, only with
    load_collision_meshes.

    With check_model, the default serial model (forward kinematics, Jacobian,
    mass matrix, gravity, velocity forces and forward dynamics) is also compared with references
    computed from the URDF alone. Differences are errors. This shows that the
    computation agrees with the URDF, not that the URDF agrees with the robot.
    It needs the whole robot, so joint_names must be None.
    """
    if check_model and joint_names is not None:
        raise ValueError("check_model requires joint_names=None")
    if load_collision_meshes and not check_meshes:
        raise ValueError("load_collision_meshes requires check_meshes=True")
    if expected_mass is not None and (
        not np.isfinite(expected_mass) or expected_mass <= 0
    ):
        raise ValueError("expected_mass must be finite and positive")
    if not np.isfinite(mass_tolerance) or mass_tolerance < 0:
        raise ValueError("mass_tolerance must be finite and nonnegative")

    from .types import Mesh

    links, joints = robot._links, robot._joints
    report = PhysicsValidationResult(
        robot=robot.name,
        expected_mass=None if expected_mass is None else float(expected_mass),
        mass_tolerance=float(mass_tolerance),
    )
    # Model-level provenance also applies when constructing a selected chain.
    note = getattr(robot, "_mass_data_note", None)
    if note:
        code, message = note
        report.add_issue(
            (
                ValidationSeverity.ERROR
                if code == "incomplete_mass_data"
                else ValidationSeverity.WARNING
            ),
            message,
            code=code,
            affects=_DYNAMICS,
            remediation="Review the source and supply verified mass properties.",
        )
    if not links:
        report.add_issue(
            ValidationSeverity.ERROR,
            "URDF has no links",
            code="no_links",
            affects=_ALL,
            remediation="Define at least one link.",
        )
        return report
    by_child = {j.child: j for j in joints.values()}
    roots = sorted(links.keys() - by_child.keys())
    if joint_names is None and len(roots) > 1:
        report.add_issue(
            ValidationSeverity.WARNING,
            f"Disconnected trees with multiple roots {roots}",
            code="multiple_roots",
            affects=_ALL,
            remediation="Connect the roots or validate each robot separately.",
        )
    selected = (
        joints.values() if joint_names is None else [joints[n] for n in joint_names]
    )
    moving = [j for j in selected if j.is_actuated]
    bodies = _body_names(joints.values(), moving)
    included = {n for names in bodies.values() for n in names}
    # A fixed mounting transform changes the screw axes, but its mass is
    # stationary. Validate the joint geometry without checking its inertia.
    geometry = included.copy()
    for joint in moving:
        parent = joint.parent
        while parent in by_child and parent not in geometry:
            upstream = by_child[parent]
            if upstream.is_actuated:
                break
            geometry.add(parent)
            parent = upstream.parent
    for joint in joints.values():
        if joint_names is None or joint.child in geometry:
            _check_joint(joint, joints, report)
    if (
        joint_names is None
        and len(roots) == 1
        and robot.actuated_joints
        and any(j.is_mimic for j in moving)
        and not any(i.code == "invalid_mimic" for i in report.errors)
    ):
        tip = robot._default_end_effector(warn=False)
        mimics = robot._mimic_joints(tip)
        if mimics:
            report.add_issue(
                ValidationSeverity.WARNING,
                f"The default screw-axis model holds {robot._describe_mimics(mimics)} at zero",
                "link",
                tip.name,
                code="mimic_tip",
                affects=("kinematics", "dynamics"),
                remediation="Choose a tip before the mimic joints or use full URDF forward kinematics.",
            )
    readable = {}  # link name -> its collision shapes, if all could be read
    for link in links.values():
        if joint_names is None or link.name in included:
            _check_link(link, report)
            _check_scales(link, report)
            loaded = []
            for shape in link.collisions:
                problem = _collision_problem(shape)
                if problem:
                    report.add_issue(
                        ValidationSeverity.ERROR,
                        problem,
                        "link",
                        link.name,
                        code="invalid_collision",
                        affects=_SIMULATION,
                        remediation="Check the collision origin, shape, dimensions and mesh scale.",
                    )
                elif not isinstance(shape.geometry, Mesh):
                    from ..collision import _link_shape

                    loaded.append(_link_shape(link.name, shape))
            if check_meshes:
                loaded += _check_meshes(link, report, load_collision_meshes)
            if len(loaded) == len(link.collisions):
                readable[link.name] = loaded
                if loaded:
                    _check_geometry(link, loaded, report)
    # The whole robot must be readable and poseable.
    if (
        load_collision_meshes
        and joint_names is None
        and len(roots) == 1
        and len(readable) == len(links)
        and any(readable.values())
        and not any("kinematics" in i.affects for i in report.errors)
    ):
        _check_home_pose(robot, [s for name in links for s in readable[name]], report)
    for child, names in bodies.items():
        if not any(links[n].collisions for n in names):
            report.add_issue(
                ValidationSeverity.WARNING,
                "Moving body has no collision geometry, including its fixed attachments",
                "link",
                child,
                code="missing_collision",
                affects=_SIMULATION,
                remediation="Add a <collision> shape to the body. Visuals are not collision shapes.",
            )
        if all(links[n].inertial is None or links[n].inertial.mass == 0 for n in names):
            report.add_issue(
                ValidationSeverity.ERROR,
                "Moving body has no mass",
                "link",
                child,
                code="massless_body",
                affects=_DYNAMICS,
                remediation="Supply mass and inertia on the moving link or a fixed descendant.",
            )
    total = sum(
        float(link.inertial.mass)
        for link in links.values()
        if link.inertial is not None
    )
    if np.isfinite(total):
        report.total_mass = total
        if (
            expected_mass is not None
            and abs(total - expected_mass) > mass_tolerance * expected_mass
        ):
            report.add_issue(
                ValidationSeverity.WARNING,
                f"Total mass {total:g} kg differs from expected {expected_mass:g} kg "
                f"by more than {mass_tolerance:.2%}",
                code="mass_mismatch",
                affects=_DYNAMICS,
                remediation="Compare base, tool and cable inclusion with the datasheet.",
            )
    if check_model:
        from ._model_check import compare_model

        compare_model(robot, report)
    return report
