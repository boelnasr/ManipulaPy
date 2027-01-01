#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""
Numerical self-check behind ``validate_physics(check_model=True)``.

The default serial model of a robot is compared at fixed random joint positions
with references that use only ``URDF.link_fk``, central differences of it and
the inertials of the URDF, not the screw axes, spatial inertias or dynamics
under test. SI units. Twists are ``[omega; v]``.

Agreement shows that the computation matches the URDF. It does not show that
the URDF matches the real robot.

Copyright (c) 2025 Mohamed Aboelnasr
"""

import warnings
from contextlib import contextmanager
from typing import TYPE_CHECKING, Dict, Iterator, List

import numpy as np

from ..backend import use_backend
from .types import JointType
from .validation import _ALL, _DYNAMICS, ValidationSeverity

if TYPE_CHECKING:
    from .core import URDF
    from .validation import PhysicsValidationResult

_SAMPLES = 10  # joint positions; the first one is zero
# Step of the central differences, rad or m. They are of fourth order, so that
# it can be this large: a small one drowns in round-off far from the origin.
_STEP = 1e-3
_GRAVITY = np.array([0.0, 0.0, -9.81])  # the default of ManipulatorDynamics
# Limits that are missing, reversed, infinite or larger than this are replaced.
_MAX_POSITION = 100.0  # rad or m

# Relative tolerances. Over the bundled robots the largest deviations are
# 3e-15 (pose), 0 (symmetry), 4e-13 (round trip) and 2e-11 (what is compared with
# central differences). The margin is for small robots far from the origin.
_TOLERANCES = {
    "pose": 1e-9,
    "jacobian": 1e-6,
    "mass_matrix": 1e-6,
    "symmetry": 1e-10,
    "gravity": 1e-6,
    "velocity": 1e-6,
    "roundtrip": 1e-6,
}
# Largest over smallest eigenvalue of the mass matrix. The bundled robots stay
# below 7e4. Forward dynamics loses about this factor times 1e-16 of relative
# accuracy in float64, and far more of it to any error in torques or masses.
_MAX_CONDITION = 1e8

# Data errors after which the serial model cannot be compared at all.
_BROKEN_GEOMETRY = {"invalid_axis", "invalid_origin", "invalid_mimic"}
# Data errors that leave the mass matrix singular or indefinite on their own.
_SINGULAR_INERTIA = {"missing_inertia", "nonpositive_inertia"}


def compare_model(robot: "URDF", report: "PhysicsValidationResult") -> Dict[str, list]:
    """Add the findings of the self-check to ``report``.

    ``report`` must hold the data checks of the whole robot. The configuration
    of ``robot`` and the active backend are left as they were.

    Returns:
        Per comparison that ran, its relative deviations at the joint positions;
        also the smallest eigenvalues and condition numbers of the mass matrix.
    """
    with _untouched(robot), use_backend("numpy"), warnings.catch_warnings():
        # The data checks have already reported what these warnings would say.
        warnings.simplefilter("ignore")
        return _compare(robot, report)


@contextmanager
def _untouched(robot: "URDF") -> Iterator[None]:
    """Restore what forward kinematics and tip selection change on ``robot``."""
    cfg, warned = dict(robot._cfg), robot._warned_end_effector
    try:
        yield
    finally:
        robot._cfg, robot._warned_end_effector = cfg, warned
        robot._fk_cache.clear()


def _skip(
    report: "PhysicsValidationResult", what: str, why: str, affects: tuple
) -> None:
    report.add_issue(
        ValidationSeverity.INFO,
        f"Model check skipped for {what}: {why}",
        code="model_check_skipped",
        affects=affects,
        remediation="Correct the URDF and check again.",
    )


def _subtree(robot: "URDF", link: str, fixed_only: bool = False) -> List[str]:
    """``link`` and the links below it, read from the URDF joints."""
    names = [link]
    for name in names:  # grows while it runs
        names += [
            joint.child
            for joint in robot._joints.values()
            if joint.parent == name
            and (joint.joint_type == JointType.FIXED or not fixed_only)
        ]
    return names


def _compare(robot: "URDF", report: "PhysicsValidationResult") -> Dict[str, list]:
    path = []
    if robot.actuated_joints:
        tip = robot._default_end_effector(warn=False).name
        try:
            path = robot.get_chain(robot.root_link.name, tip)
        except ValueError as exc:  # several separate trees
            _skip(report, "the model", str(exc), _ALL)
            return {}
    chain = [j for j in path if j.is_actuated and not j.is_mimic]
    if not chain:
        _skip(report, "the model", "no moving joint leads to a tip", _ALL)
        return {}
    # The model holds mimic joints. Behind its last joint that only moves the
    # tip away from the model; between two of its joints it changes every body
    # that follows.
    mimics = [j for j in path if j.is_mimic]
    if any(j in mimics for j in path[: path.index(chain[-1])]):
        _skip(
            report,
            "the model",
            f"the default tip is behind {robot._describe_mimics(mimics)}",
            _ALL,
        )
        return {}
    if mimics:
        _skip(
            report,
            "the motion of the tip relative to the last modelled body",
            f"the model holds {robot._describe_mimics(mimics)}",
            ("kinematics",),
        )
    for joint in chain:
        if joint.joint_type in (JointType.PLANAR, JointType.FLOATING):
            _skip(
                report,
                "the model",
                f"joint '{joint.name}' is {joint.joint_type.name.lower()}, "
                "which the serial model does not support",
                _ALL,
            )
            return {}

    # The links each joint of the model moves. The default tip stops before a
    # gripper, and the last body then carries it.
    bodies = [_subtree(robot, j.child, fixed_only=True) for j in chain]
    last = bodies[-1]
    for base in robot._grippers():
        if base in last:
            last += [n for n in _subtree(robot, base) if n not in last]
    modelled = {name for body in bodies for name in body}

    used = {j.name for j in path}
    used |= {j.name for j in robot._joints.values() if j.child in modelled}
    for issue in report.errors:
        if issue.code in _BROKEN_GEOMETRY and issue.element_name in used:
            _skip(
                report,
                "the model",
                f"{issue.message} (joint '{issue.element_name}')",
                _ALL,
            )
            return {}

    links = robot._links
    left_out = {
        name: float(links[name].inertial.mass)
        for name in _subtree(robot, chain[0].child)
        if name not in modelled
        and links[name].inertial is not None
        and links[name].inertial.mass > 0
    }
    if left_out:
        report.add_issue(
            ValidationSeverity.WARNING,
            f"The default model leaves out {sum(left_out.values()):.3g} kg behind "
            f"other moving joints ({', '.join(sorted(left_out))}), so its torques "
            "are too small",
            code="model_mass_left_out",
            affects=_DYNAMICS,
            remediation="Add the mass to a modelled link, or allow for it as a load.",
        )

    errors = [i for i in report.errors if i.element_name in modelled]
    why = next((i.message for i in errors if i.code == "invalid_inertial"), None)
    if why is None and not all(
        any(links[n].inertial is not None and links[n].inertial.mass > 0 for n in body)
        for body in bodies
    ):
        why = "a moving body has no mass"
    if why:
        _skip(report, "the dynamics", why, _DYNAMICS)
    singular = any(i.code in _SINGULAR_INERTIA for i in errors)
    if singular and not why:
        _skip(
            report,
            "positive definiteness and forward dynamics",
            "a link has no valid inertia",
            _DYNAMICS,
        )

    try:
        model = (
            robot.to_serial_manipulator() if why else robot.to_manipulator_dynamics()
        )
    except ValueError as exc:
        _skip(report, "the model", str(exc), _ALL)
        return {}

    deviations = _deviations(
        robot,
        model,
        chain,
        tip,
        [] if why else bodies,
        held=bool(mimics),
        singular=singular,
    )
    _report(report, tip, deviations)
    return deviations


def _positions(robot: "URDF", chain: list, rng: np.random.Generator) -> np.ndarray:
    """Zero and random joint positions within the limits, shape ``(samples, n)``."""
    bounds = []
    for joint in chain:
        low, high = robot._joint_limit(joint)
        if not (low < high and max(abs(low), abs(high)) <= _MAX_POSITION):
            high = 0.5 if joint.joint_type == JointType.PRISMATIC else np.pi
            low = -high
        bounds.append((low, high))
    low, high = np.array(bounds).T
    random = rng.uniform(low, high, (_SAMPLES - 1, len(chain)))
    return np.vstack([np.zeros(len(chain)), random])


def _twists(T: np.ndarray, dT: np.ndarray, frame: str) -> np.ndarray:
    """Jacobian of the pose ``T`` from its derivatives ``dT`` (n, 4, 4)."""
    inverse = np.linalg.inv(T)
    twist = dT @ inverse if frame == "space" else inverse @ dT
    omega = [twist[:, j, i] - twist[:, i, j] for i, j in ((1, 2), (2, 0), (0, 1))]
    return np.vstack([0.5 * np.array(omega), twist[:, :3, 3].T])


_OFFSETS = (-2, -1, 1, 2)  # in steps


def _difference(values: list) -> np.ndarray:
    """Derivative from the values at ``_OFFSETS``."""
    a, b, c, d = values
    return (a - 8 * b + 8 * c - d) / (12 * _STEP)


def _deviations(
    robot: "URDF",
    model: object,
    chain: list,
    tip: str,
    bodies: list,
    *,
    held: bool,
    singular: bool,
) -> Dict[str, list]:
    """Relative deviations of ``model`` per sample.

    ``bodies`` empty: kinematics only. ``held``: mimic joints separate the tip
    from the last modelled body, so the tip stays on that body as at zero.
    """
    rng = np.random.default_rng(0)
    names = [joint.name for joint in chain]
    n = len(names)
    zero = {joint.name: 0.0 for joint in robot.actuated_joints}

    def fk(q: np.ndarray) -> Dict[str, np.ndarray]:
        return robot.link_fk({**zero, **dict(zip(names, q))}, use_names=True)

    end, mount = tip, np.eye(4)
    if held:
        home = fk(np.zeros(n))
        end = chain[-1].child
        mount = np.linalg.inv(home[end]) @ home[tip]

    # (link name, CoM frame in the link frame, spatial inertia in that frame)
    inertials = []
    for name in dict.fromkeys(name for body in bodies for name in body):
        data = robot._links[name].inertial
        if data is None:
            continue
        G = data.mass * np.eye(6)
        G[:3, :3] = data.inertia
        inertials.append((name, data.origin.matrix, G))

    found: Dict[str, list] = {}

    def note(quantity: str, value: float) -> None:
        found.setdefault(quantity, []).append(value)

    for q in _positions(robot, chain, rng):
        here = fk(q)
        near = [[fk(q + k * step) for k in _OFFSETS] for step in _STEP * np.eye(n)]

        def derivative(name: str) -> np.ndarray:
            return np.array([_difference([p[name] for p in poses]) for poses in near])

        T, dT = here[end] @ mount, derivative(end) @ mount
        # Both frames: "space" is what the dynamics use (the spatial twist, v
        # being the velocity of the point at the origin, not of the tip);
        # "body" and B_list serve inverse kinematics.
        for frame in ("space", "body"):
            pose = model.forward_kinematics(q, frame=frame)
            distance = np.linalg.norm(pose[:3, 3] - T[:3, 3])
            note("pose", distance / max(1.0, np.linalg.norm(T[:3, 3])))
            note("pose", np.abs(pose[:3, :3] - T[:3, :3]).max())
            expected = _twists(T, dT, frame)
            error = np.linalg.norm(model.jacobian(q, frame=frame) - expected, axis=0)
            note(
                "jacobian",
                np.max(error / np.maximum(1.0, np.linalg.norm(expected, axis=0))),
            )
        if not bodies:
            continue

        M_ref = np.zeros((n, n))
        g_ref, g_scale = np.zeros(n), np.zeros(n)
        for name, offset, G in inertials:
            dT_com = derivative(name) @ offset
            J = _twists(here[name] @ offset, dT_com, "body")
            M_ref += J.T @ G @ J
            velocity = dT_com[:, :3, 3]  # of the centre of mass, per joint
            mass = G[5, 5]
            g_ref -= mass * velocity @ _GRAVITY  # dU/dq, U = -m g.p
            g_scale += (
                mass * np.linalg.norm(_GRAVITY) * np.linalg.norm(velocity, axis=1)
            )

        M = model.mass_matrix(q)
        # Each entry against the inertia of its own two joints, so that an
        # error at the wrist is not hidden by the inertia at the shoulder. The
        # floor keeps a joint without inertia from turning round-off into one.
        diagonal = np.diag(M_ref)
        inertia = np.sqrt(np.maximum(diagonal, max(1e-6 * diagonal.max(), 1e-9)))
        note("mass_matrix", np.max(np.abs(M - M_ref) / np.outer(inertia, inertia)))
        note("symmetry", np.abs(M - M.T).max() / max(np.abs(M).max(), 1e-12))
        # Against the largest torque the masses behind the joint could need,
        # with at least a 1 cm lever: a balanced joint needs none.
        total = sum(G[5, 5] for _, _, G in inertials)
        scale = np.maximum(g_scale, 0.01 * np.linalg.norm(_GRAVITY) * total)
        note("gravity", np.max(np.abs(model.gravity_forces(q) - g_ref) / scale))

        # Coriolis and centrifugal forces come from a recursion of their own, so
        # the mass matrix compared above is a reference for them:
        # c_i = (dM_ij/dq_k - dM_jk/dq_i / 2) dq_j dq_k. An error is set against
        # the inertias, as above, at the speed of the fastest joint.
        velocity = rng.uniform(-1.0, 1.0, n)  # rad/s or m/s
        rest, no_wrench = np.zeros(n), np.zeros(6)
        dM = np.array(
            [
                _difference([model.mass_matrix(q + k * step) for k in _OFFSETS])
                for step in _STEP * np.eye(n)
            ]
        )
        c_ref = velocity @ (dM @ velocity) - 0.5 * (dM @ velocity) @ velocity
        c = model.inverse_dynamics(q, velocity, rest, np.zeros(3), no_wrench)
        speed = np.sqrt(velocity @ M_ref @ velocity) * np.abs(velocity).max()
        note("velocity", np.max(np.abs(c - c_ref) / (inertia * max(speed, 1e-9))))

        if singular:
            continue
        eigenvalues = np.linalg.eigvalsh(0.5 * (M + M.T))
        smallest = eigenvalues[0]
        note("smallest_eigenvalue", smallest)
        condition = eigenvalues[-1] / smallest if smallest > 0 else np.inf
        note("condition", condition)
        if condition <= _MAX_CONDITION:
            acceleration = rng.uniform(-2.0, 2.0, n)  # rad/s^2 or m/s^2
            torque = model.inverse_dynamics(
                q, velocity, acceleration, _GRAVITY, no_wrench
            )
            back = model.forward_dynamics(q, velocity, torque, _GRAVITY, no_wrench)
            note(
                "roundtrip",
                np.linalg.norm(back - acceleration) / np.linalg.norm(acceleration),
            )
    return found


def _report(
    report: "PhysicsValidationResult", tip: str, deviations: Dict[str, list]
) -> None:
    """Turn deviations above the tolerances into issues."""

    def add(severity, code, message, affects) -> None:
        report.add_issue(
            severity,
            message,
            "link",
            tip,
            code=code,
            affects=affects,
            remediation=(
                "Do not rely on this model. Report the URDF to ManipulaPy."
                if severity == ValidationSeverity.ERROR
                else "Check masses and inertias before using forward dynamics."
            ),
        )

    for quantity, code, what, affects in (
        ("pose", "model_pose_mismatch", "End-effector pose", _ALL),
        ("jacobian", "model_jacobian_mismatch", "Jacobian", _ALL),
        ("mass_matrix", "model_mass_matrix_mismatch", "Mass matrix", _DYNAMICS),
        (
            "symmetry",
            "model_mass_matrix_mismatch",
            "Symmetry of the mass matrix",
            _DYNAMICS,
        ),
        ("gravity", "model_gravity_mismatch", "Gravity torque", _DYNAMICS),
        (
            "velocity",
            "model_velocity_force_mismatch",
            "Coriolis and centrifugal force",
            _DYNAMICS,
        ),
        (
            "roundtrip",
            "model_dynamics_roundtrip",
            "Forward dynamics of the inverse dynamics torques",
            _DYNAMICS,
        ),
    ):
        if quantity not in deviations:
            continue
        worst, limit = np.max(deviations[quantity]), _TOLERANCES[quantity]
        if not worst <= limit:  # also catches NaN
            add(
                ValidationSeverity.ERROR,
                code,
                f"{what} of the serial model is off by {worst:.2g} "
                f"(relative, tolerance {limit:g})",
                affects,
            )
    if "condition" not in deviations:
        return
    smallest = np.min(deviations["smallest_eigenvalue"])
    condition = np.max(deviations["condition"])
    if not smallest > 0:
        add(
            ValidationSeverity.ERROR,
            "model_mass_matrix_not_positive_definite",
            "Mass matrix is not positive definite "
            f"(smallest eigenvalue {smallest:.3g})",
            _DYNAMICS,
        )
    elif condition > _MAX_CONDITION:
        add(
            ValidationSeverity.WARNING,
            "model_ill_conditioned",
            f"Mass matrix condition number {condition:.2g} exceeds "
            f"{_MAX_CONDITION:g}, so forward dynamics is numerically unreliable",
            _DYNAMICS,
        )
