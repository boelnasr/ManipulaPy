# SPDX-License-Identifier: AGPL-3.0-or-later
"""URDF preflight and motor command checks at the PyBullet boundary.

Strict simulation, or an explicit ``joint_names`` or ``velocity_limits``, rejects
what does not fit. The default warns once, stays within the known limits and
otherwise behaves as before. Values that are not finite are always rejected.
"""

import logging
from functools import partial
from pathlib import Path
from types import ModuleType

import numpy as np

from ManipulaPy.urdf.parser import URDFParser

from . import _runtime
from .joint_mapping import JointMapping

# Shared with Simulation.setup_logger.
_logger = logging.getLogger("SimulationLogger")
# N (or N m) for a joint without an effort rating, in the default mode only.
_FALLBACK_EFFORT = 1000.0
# rad or m. Planners return float32, which can round past an exact limit.
_POSITION_TOLERANCE = 1e-6
# rad or m. GUI slider travel on a side without a position limit.
_SLIDER_FALLBACK_SPAN = 2 * np.pi


class _Client:
    """Keep calls on the selected world, including calls inside URDF helpers."""

    def __init__(self, module, client_id):
        self.module = module
        self.client_id = client_id

    def __getattr__(self, name):
        attr = getattr(self.module, name)
        if callable(attr):
            return partial(attr, physicsClientId=self.client_id)
        return attr


def client(sim):
    """Bind the PyBullet module. Already bound client objects need no ID."""
    p = _runtime.p
    client_id = getattr(sim, "physics_client", None)
    if client_id is not None and isinstance(p, ModuleType):
        return _Client(p, client_id)
    return p


def _warn_once(sim, key, message):
    seen = sim.__dict__.setdefault("_safety_warnings", set())
    if key not in seen:
        seen.add(key)
        _logger.warning(message)


def _exact(sim):
    """Whether limits and joint order must fit the model exactly."""
    return (
        getattr(sim, "strict", False)
        or getattr(sim, "_requested_joint_names", None) is not None
    )


def _real(values, name):
    data = np.asarray(values)
    if data.dtype.kind not in "iuf":
        raise ValueError(f"{name} must contain real numbers")
    data = data.astype(float, copy=False)
    if np.isnan(data).any():
        raise ValueError(f"{name} must not contain NaN")
    return data


def _finite(values, name):
    data = _real(values, name)
    if not np.isfinite(data).all():
        raise ValueError(f"{name} must be finite")
    return data


def _magnitudes(sim, values, n, name):
    """One symmetric cap per joint from the caller's magnitudes or (min, max) pairs."""
    data = _real(values, name)  # infinite means no limit
    strict = getattr(sim, "strict", False)
    torque = name == "torque_limits"
    if torque and data.shape == (n, 2):
        # A symmetric PyBullet force cap must fit BOTH directional bounds.
        both = np.minimum(-data[:, 0], data[:, 1])
        one_sided = (both <= 0) & np.any(data != 0, axis=1)
        if one_sided.any() and not strict:
            _warn_once(sim, "one_sided", f"{name} allow one direction only for a joint")
            both = np.where(one_sided, np.max(np.abs(data), axis=1), both)
        data = both
    # The default mode accepts 0 for a motor without force, as PyBullet does.
    passive = torque and not strict
    if data.shape != (n,) or np.any(data < 0 if passive else data <= 0):
        raise ValueError(f"{name} must supply one positive magnitude per joint")
    return data


def _caps(sim, urdf, name):
    strict = getattr(sim, "strict", False)
    supplied = getattr(sim, name, None)
    caps = _real(urdf, name)
    if strict and np.any(caps < 0):
        raise ValueError(f"Negative URDF {name}")
    # A missing, zero or negative URDF value carries no usable actuator rating.
    caps = np.where(caps <= 0, np.inf, caps)
    if supplied is not None:
        caps = np.minimum(caps, _magnitudes(sim, supplied, len(caps), name))
    if strict and not np.isfinite(caps).all():
        raise ValueError(
            f"Missing {name}. Supply positive limits for all moving joints."
        )
    return caps


def _position_bounds(sim, model_bounds):
    """Intersect the caller's joint_limits with the model's, in command order."""
    try:
        # SerialManipulator uses (None, None) for a joint without limits.
        pairs = [
            (-np.inf if lower is None else lower, np.inf if upper is None else upper)
            for lower, upper in sim.joint_limits
        ]
        bounds = _real(pairs, "joint_limits")
        if bounds.shape != model_bounds.shape:
            raise ValueError(
                f"joint_limits must have shape {model_bounds.shape} in command order"
            )
        bounds = np.column_stack(
            (
                np.maximum(bounds[:, 0], model_bounds[:, 0]),
                np.minimum(bounds[:, 1], model_bounds[:, 1]),
            )
        )
        if np.any(bounds[:, 0] > bounds[:, 1]):
            raise ValueError(
                "Position limits must be ordered and overlap the URDF limits"
            )
    except (TypeError, ValueError) as exc:
        if _exact(sim):
            raise ValueError(f"Invalid joint_limits: {exc}") from exc
        # Common for grippers: joint_limits of the arm only.
        _warn_once(sim, "joint_limits", f"{exc}. Using the URDF position limits.")
        return model_bounds
    return bounds


def _mapped_bounds(sim, mapping):
    bounds = np.reshape(
        np.asarray(mapping.position_limits, dtype=float), (len(mapping.joint_names), 2)
    )
    if np.isnan(bounds).any():
        raise ValueError("Invalid URDF position limits")
    inverted = bounds[:, 0] > bounds[:, 1]
    if inverted.any() and not _exact(sim):
        # PyBullet reads lower > upper as a joint without limits.
        names = [n for n, bad in zip(mapping.joint_names, inverted) if bad]
        _warn_once(
            sim, "inverted", f"URDF limits with lower > upper are ignored: {names}"
        )
        bounds[inverted] = -np.inf, np.inf
    return _position_bounds(sim, bounds)


def limits(sim, mapping):
    """Intersect caller and model limits in command order."""
    return (
        _mapped_bounds(sim, mapping),
        _caps(sim, mapping.effort_limits, "torque_limits"),
        _caps(sim, mapping.velocity_limits, "velocity_limits"),
    )


def preflight(sim):
    """Check inputs before connecting to or resetting an existing world."""
    if not np.isfinite(sim.time_step) or sim.time_step <= 0:
        raise ValueError("time_step must be finite and positive")
    if not np.isfinite(sim.real_time_factor) or sim.real_time_factor <= 0:
        raise ValueError("real_time_factor must be finite and positive")
    path = Path(sim.urdf_file_path)
    if not path.is_file():
        candidate = Path(_runtime.pybullet_data.getDataPath()) / path
        if candidate.is_file():
            path = candidate
        elif not sim.strict and sim._requested_joint_names is None:
            # PyBullet can also resolve models via its own search path.
            return None
        else:
            raise FileNotFoundError(f"Cannot verify URDF {path}")
    try:
        # A file that PyBullet reads differently must not pass a check.
        robot = URDFParser.parse_file(path, expanded_only=True)
        mapping = JointMapping.from_urdf(robot, sim._requested_joint_names, sim.strict)
    except ValueError as exc:
        if _exact(sim):
            raise
        _warn_once(sim, "mapping", f"{exc}. Limits in the URDF are not applied.")
        return None
    if sim.strict:
        report = robot.validate_physics()
        errors = report.simulation_errors
        if errors:
            raise ValueError(
                "Strict simulation rejected the URDF. " + " ".join(map(str, errors))
            )
        # PyBullet invents 1 kg for a moving link without an inertial block,
        # even if the native chain can merge a fixed payload into that body.
        for joint in robot.joints:
            if joint.is_actuated:
                body = robot.link_map[joint.child].inertial
                if body is None or body.mass <= 0:
                    raise ValueError(
                        f"PyBullet needs positive mass on moving link {joint.child!r}"
                    )
    if sim.strict or sim._requested_joint_names is not None:
        if not mapping.joint_names:
            raise ValueError("No moving joints to command")
        limits(sim, mapping)
    return robot


def _verify_loaded_body(pb, robot_id, robot):
    """Catch collision shapes or mass properties discarded during import."""
    links = {-1: robot.root_link.name}
    for i in range(pb.getNumJoints(robot_id)):
        links[i] = pb.getJointInfo(robot_id, i)[12].decode()
    for i, name in links.items():
        link = robot.link_map[name]
        if link.collisions and len(pb.getCollisionShapeData(robot_id, i) or ()) < len(
            link.collisions
        ):
            raise ValueError(f"PyBullet dropped collision geometry for {name!r}")
        if i == -1:
            continue  # fixed base
        data = link.inertial
        mass, _, diagonal, xyz, quat = pb.getDynamicsInfo(robot_id, i)[:5]
        if not np.isclose(mass, data.mass if data else 0, atol=1e-10):
            raise ValueError(f"PyBullet changed mass for {name!r}")
        if data and data.mass > 0:
            rotation = np.reshape(pb.getMatrixFromQuaternion(quat), (3, 3))
            to_link = data.origin.matrix[:3, :3]
            expected = to_link @ data.inertia @ to_link.T
            # PyBullet's quaternions leave up to 4e-7 of the largest moment.
            if not np.allclose(xyz, data.origin.xyz, atol=1e-8) or not np.allclose(
                rotation @ np.diag(diagonal) @ rotation.T,
                expected,
                atol=1e-5 * np.abs(expected).max(),
                rtol=0,
            ):
                raise ValueError(
                    f"PyBullet changed inertia or centre of mass for {name!r}"
                )


def bind_robot(sim, robot):
    """Record the verified joint order once for all command and state paths."""
    pb = client(sim)
    if robot is None:
        sim.non_fixed_joints = [
            i
            for i in range(pb.getNumJoints(sim.robot_id))
            if pb.getJointInfo(sim.robot_id, i)[2] != pb.JOINT_FIXED
        ]
        sim._mapping = None
        sim.joint_names = None
    else:
        mapping = JointMapping.bind(
            robot,
            pb,
            sim.robot_id,
            joint_names=sim._requested_joint_names,
            strict=sim.strict,
        )
        if sim.strict:
            _verify_loaded_body(pb, sim.robot_id, robot)
        sim._mapping = mapping
        sim.joint_names = mapping.joint_names
        sim.non_fixed_joints = list(mapping.indices)
    sim.home_position = np.zeros(len(sim.non_fixed_joints))
    if sim._mapping is not None:
        # Zero can lie outside the limits, as for panda_joint4.
        bounds = _mapped_bounds(sim, sim._mapping)
        sim.home_position = np.clip(sim.home_position, bounds[:, 0], bounds[:, 1])
    if sim.strict:
        for index, value in zip(sim.non_fixed_joints, sim.home_position):
            pb.resetJointState(sim.robot_id, index, float(value))


def command_limits(sim):
    """Reject stale mappings and re-check editable limits before dispatch."""
    mapping = getattr(sim, "_mapping", None)
    if mapping is not None:
        if (
            tuple(sim.non_fixed_joints) != mapping.indices
            or sim.joint_names != mapping.joint_names
        ):
            raise ValueError(
                "Joint order changed after binding. Reload the simulation."
            )
        return limits(sim, mapping)
    if getattr(sim, "strict", False):
        raise ValueError("Strict simulation requires a verified joint mapping")
    n = len(sim.non_fixed_joints)
    bounds = getattr(sim, "joint_limits", None)
    if bounds is not None:
        unlimited = np.tile([-np.inf, np.inf], (n, 1))
        bounds = _position_bounds(sim, unlimited)
    efforts = _caps(sim, np.zeros(n), "torque_limits")
    speeds = _caps(sim, np.zeros(n), "velocity_limits")
    return bounds, efforts, speeds


def slider_ranges(sim):
    """Finite (lower, upper) per joint for the GUI, inside the position limits.

    rad for revolute and continuous joints, m for prismatic joints. Finite
    limits are kept; only a side without a limit gets a fallback.
    """
    bounds, _, _ = command_limits(sim)
    if bounds is None:
        bounds = np.tile([-np.inf, np.inf], (len(sim.non_fixed_joints), 1))
    lower, upper = bounds[:, 0], bounds[:, 1]
    # The fallback is measured from zero, or from a limit beyond zero.
    low = np.where(
        np.isfinite(lower), lower, np.minimum(upper, 0) - _SLIDER_FALLBACK_SPAN
    )
    high = np.where(
        np.isfinite(upper), upper, np.maximum(lower, 0) + _SLIDER_FALLBACK_SPAN
    )
    return np.column_stack((low, high)).tolist()


def widget_ranges(ranges):
    """Slider ranges as the PyBullet GUI can hold them.

    The GUI stores float32, so a bound can round outside its limit; round inward
    instead. It segfaults on an infinite value or unless min < max, so a locked
    joint gets a range of about the position tolerance.
    """
    largest = np.finfo(np.float32).max
    exact = np.clip(np.reshape(ranges, (-1, 2)), -largest, largest)
    low, high = exact.astype(np.float32).T
    up, down = np.float32(np.inf), np.float32(-np.inf)
    low = np.where(low < exact[:, 0], np.nextafter(low, up), low)
    # Room for a finite upper end above it.
    low = np.minimum(low, np.nextafter(np.float32(largest), down))
    high = np.where(high > exact[:, 1], np.nextafter(high, down), high)
    locked = np.maximum(
        np.nextafter(low, up), np.float32(low + _POSITION_TOLERANCE / 2)
    )
    high = np.where(high > low, high, locked)
    return np.column_stack((low, high)).tolist()


def undo_widget_rounding(sim, values):
    """Slider readings with the float32 rounding at a limit undone.

    Next to a large limit one float32 step exceeds the position tolerance, so
    strict mode would reject the slider's own value. Any other reading is kept.
    """
    values = np.asarray(values, dtype=np.float64)
    ranges = np.reshape(slider_ranges(sim), (-1, 2))
    if values.shape != (len(ranges),):
        return values.tolist()  # manual_control reports the wrong count
    nearest = np.clip(values, ranges[:, 0], ranges[:, 1])
    with np.errstate(over="ignore", invalid="ignore"):
        step = np.spacing(np.abs(nearest).astype(np.float32))
        rounded = np.abs(nearest - values) <= np.maximum(_POSITION_TOLERANCE, 2 * step)
    return np.where(rounded, nearest, values).tolist()


def _within_limits(sim, q, bounds):
    """Return q inside the limits. Strict mode refuses to change a command."""
    if bounds is None:
        return q
    clipped = np.clip(q, bounds[:, 0], bounds[:, 1])
    if np.any(np.abs(clipped - q) > _POSITION_TOLERANCE):
        message = "Joint position outside the effective position limits"
        if _exact(sim):
            raise ValueError(message)
        _warn_once(sim, "position", f"{message}. The command is clipped to them.")
    return clipped


def send_positions(sim, positions, forces):
    """Validate all joints before submitting any part of a command."""
    n = len(sim.non_fixed_joints)
    q = _finite(positions, "joint_positions")
    if q.shape != (n,):
        raise ValueError(f"Expected {n} joint positions")
    bounds, effort, velocity = command_limits(sim)
    q = _within_limits(sim, q, bounds)
    if forces is not None:
        requested = _finite(forces, "forces")
        if requested.shape != (n,) or np.any(requested < 0):
            raise ValueError(f"Expected {n} nonnegative forces")
        effort = np.minimum(effort, requested)
    unrated = ~np.isfinite(effort)
    if unrated.any():
        message = "Missing effort limits. Supply torque_limits or explicit forces"
        if getattr(sim, "strict", False):
            raise ValueError(message)
        _warn_once(sim, "effort", f"{message}. Using {_FALLBACK_EFFORT:g} N or N m.")
        effort = np.where(unrated, _FALLBACK_EFFORT, effort)
    pb = client(sim)
    if not np.isfinite(velocity).any():
        pb.setJointMotorControlArray(
            sim.robot_id,
            sim.non_fixed_joints,
            pb.POSITION_CONTROL,
            targetPositions=q.tolist(),
            forces=effort.tolist(),
        )
        return
    # The array API has no per-motor maxVelocity. changeDynamics can affect
    # the whole multibody, so use individual position motors instead.
    for i, index in enumerate(sim.non_fixed_joints):
        options = (
            {"maxVelocity": float(velocity[i])} if np.isfinite(velocity[i]) else {}
        )
        pb.setJointMotorControl2(
            sim.robot_id,
            index,
            pb.POSITION_CONTROL,
            targetPosition=float(q[i]),
            force=float(effort[i]),
            **options,
        )


def trajectory(sim, positions, backend):
    """Validate the complete path before the first motor command or time step."""
    host = (
        backend.to_numpy(positions)
        if backend.is_backend_array(positions)
        else list(positions)
    )
    q = _finite(host, "desired_positions").copy()
    if not q.size:
        raise ValueError("desired_positions is empty; nothing to track")
    if q.ndim != 2:
        raise ValueError("desired_positions must have shape (N waypoints x DOF)")
    if q.shape[1] != len(sim.non_fixed_joints):
        raise ValueError(
            f"desired_positions joint count mismatch: expected {len(sim.non_fixed_joints)}, got {q.shape[1]}"
        )
    bounds, _, speed = command_limits(sim)
    q = _within_limits(sim, q, bounds)
    if not np.isfinite(sim.time_step) or sim.time_step <= 0:
        raise ValueError("time_step must be finite and positive")
    if np.any(np.abs(np.diff(q, axis=0)) > speed * sim.time_step * (1 + 1e-9)):
        message = "Trajectory exceeds a joint velocity limit"
        if _exact(sim) or getattr(sim, "velocity_limits", None) is not None:
            raise ValueError(message)
        _warn_once(sim, "velocity", f"{message}. The motors will lag behind it.")
    return q
