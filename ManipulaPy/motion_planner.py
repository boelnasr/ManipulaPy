#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""
Joint-space motion planning around obstacles - ManipulaPy

:func:`plan_motion` searches for a collision-free joint motion using a validity
check supplied by the caller, and returns it with timing. All joint values are
in rad, velocities in rad/s, accelerations in rad/s^2 and times in s.

The work is done in layers:

1. search: straight lines, else RRT-Connect, then random shortening;
2. geometry: straight pieces, with corners rounded by parabolas;
3. timing: one backward and one forward pass along the path (as TOPP-RA);
4. final check: every sample of the timed motion, else plan again.

Several end configurations can be given, and the shortest of several confirmed
motions can be asked for.

The geometry is checked at points where no joint moves more than
``max_joint_step`` from one to the next. An obstacle thinner than such a step
can be missed between two samples; every returned sample has itself passed the
check. Jerk is not limited.

Only the standard library and NumPy are used, whatever backend is active.

Copyright (c) 2025 Mohamed Aboelnasr
Licensed under the GNU Affero General Public License v3.0 or later (AGPL-3.0-or-later)
"""

import time
from dataclasses import dataclass
from typing import Callable, Iterator, List, Optional, Sequence, Tuple

import numpy as np

__all__ = ["MotionPlan", "PlanningError", "plan_motion"]

_TREE_STEP = 0.5  # rad, Euclidean: longest edge of the search trees
_SHORTCUT_ATTEMPTS = 60
_CORNER_ATTEMPTS = 5  # the largest radius, then four halvings
_TIMING_STEP = 0.02  # rad of path length per interval of constant s''
_SAMPLE_BATCH = 4096  # validate dense motions before allocating more samples
_SAME_POINT = 1e-9  # rad: waypoints closer than this are one point
_STEP_HALVINGS = 4  # of max_joint_step, after motions with a blocked sample
# Timing works with s'^2, so the square of a limit must not underflow: 1.5e-154.
_SMALLEST_LIMIT = float(np.sqrt(np.finfo(np.float64).tiny))
# Of an acceleration limit. An x1 term that moves a constraint less is left out:
# dividing by it would magnify rounding about as much as leaving it out costs.
_NEGLIGIBLE = 1e-8
# s. The number of samples is duration / sample_period and must stay finite, but
# the duration is not known yet when the arguments are checked.
_SMALLEST_PERIOD = 1e-12


@dataclass(frozen=True)
class MotionPlan:
    """A timed joint motion that starts and ends at rest.

    Attributes:
        waypoints: (m, n) corners of the path before rounding, rad.
        times: (k,) s, starts at 0, strictly increasing.
        positions: (k, n) rad.
        velocities: (k, n) rad/s.
        accelerations: (k, n) rad/s^2. They jump where pieces of the path meet.
    """

    waypoints: np.ndarray
    times: np.ndarray
    positions: np.ndarray
    velocities: np.ndarray
    accelerations: np.ndarray


class PlanningError(RuntimeError):
    """No motion was found.

    Attributes:
        reason: ``"start_invalid"``, ``"goal_invalid"`` (every goal is blocked)
            or ``"timeout"``. An impossible problem also ends as ``"timeout"``.
    """

    def __init__(self, reason: str) -> None:
        super().__init__(f"motion planning failed: {reason}")
        self.reason = reason


def plan_motion(
    start: np.ndarray,
    goal: np.ndarray,
    is_valid: Callable[[np.ndarray], bool],
    *,
    joint_limits: Sequence[Tuple[float, float]],
    velocity_limits: np.ndarray,
    acceleration_limits: np.ndarray,
    max_joint_step: float = 0.05,
    timeout: float = 5.0,
    attempts: int = 1,
    sample_period: float = 0.01,
    seed: Optional[int] = None,
) -> MotionPlan:
    """Find a collision-free joint motion from ``start`` to ``goal`` and time it.

    Args:
        start: (n,) joint angles, rad.
        goal: (n,) joint angles, rad, or (m, n) alternatives, for example all IK
            solutions of one pose. The motion ends exactly at one of them.
        is_valid: Gets its own (n,) float64 copy of a configuration in rad and
            returns whether it is free. Anything falsy means blocked. Its
            exceptions are passed on unchanged, so raising also cancels.
        joint_limits: n pairs (lower, upper), rad. Joints never wrap around.
        velocity_limits: (n,) rad/s, positive.
        acceleration_limits: (n,) rad/s^2, positive. Take them from the robot's
            data sheet; URDF files do not contain them.
        max_joint_step: Largest change of any joint between two checks of the
            path, rad. Obstacles thinner than a step can be missed. It is halved,
            at most four times, after every second motion with a blocked sample.
        timeout: Time for the whole call, s. It is tested before every check,
            so one slow check can overrun it. Computing the timing between
            checks is not interrupted either. Samples are computed and checked
            in batches. Smoothing gets at most half of what is
            left when a path is found, to leave time to check samples; at most
            half of that goes to shortening, to leave time to round the corners.
        attempts: Plan up to this many confirmed motions and return the one with
            the shortest duration. It ends earlier when no goal can be reached
            more than 0.1 % faster, or at the deadline with the best so far. So a
            large value means: keep improving until the time is up.
        sample_period: Largest time between two returned samples, s, at least
            1e-12. Every sample costs one check, so a tiny period makes calls
            slower.
        seed: Makes searches repeatable, unless the deadline cuts them short.

    Returns:
        The timed motion, every position of which has passed ``is_valid``. If
        ``start`` equals a goal, it is one sample at time 0.

    Raises:
        ValueError: Bad arguments; ``is_valid`` has not been called.
        PlanningError: Start or every goal is blocked, or no motion with all
            its samples checked was found in time.
    """
    start = _vector(start, "start")
    size = start.size
    goals = _goal_rows(goal, size)
    lower, upper = _joint_bounds(joint_limits, size)
    for name, value in (("start", start), ("goal", goals)):
        if np.any(value < lower) or np.any(value > upper):
            raise ValueError(f"{name} is outside joint_limits")
    velocity_limits = _vector(velocity_limits, "velocity_limits", size)
    acceleration_limits = _vector(acceleration_limits, "acceleration_limits", size)
    for name, value in (
        ("velocity_limits", velocity_limits),
        ("acceleration_limits", acceleration_limits),
        ("max_joint_step", max_joint_step),
        ("timeout", timeout),
        ("sample_period", sample_period),
    ):
        if not np.all(np.isfinite(value) & (np.asarray(value) > 0)):
            raise ValueError(f"{name} must be finite and positive")
    for name, value in (
        ("max_joint_step", max_joint_step),
        ("timeout", timeout),
        ("sample_period", sample_period),
    ):
        if np.ndim(value) != 0:
            raise ValueError(f"{name} must be a single number")
    for name, value in (
        ("velocity_limits", velocity_limits),
        ("acceleration_limits", acceleration_limits),
    ):
        if np.any(value < _SMALLEST_LIMIT):
            raise ValueError(f"{name} is too small to time a motion")
    if sample_period < _SMALLEST_PERIOD:
        raise ValueError(f"sample_period must be at least {_SMALLEST_PERIOD} s")
    if (
        not isinstance(attempts, (int, np.integer))
        or isinstance(attempts, bool)
        or attempts < 1
    ):
        raise ValueError("attempts must be an integer, at least 1")
    # NumPy scalar arithmetic can round the monotonic clock down to float32.
    timeout = float(timeout)
    sample_period = float(sample_period)
    max_joint_step = float(max_joint_step)
    # No edge or corner inside joint_limits is longer than this, rad. Its count
    # of steps must stay finite even after all the halvings.
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        longest = (upper - lower).max() * np.sqrt(size)
        if not np.isfinite(longest / (max_joint_step / 2**_STEP_HALVINGS)):
            raise ValueError("max_joint_step is too small for joint_limits")
    rng = np.random.default_rng(seed)
    deadline = time.monotonic() + timeout
    checker = _Checker(is_valid, max_joint_step, deadline)

    best, confirmed = None, 0
    try:
        if not checker.point(start):
            raise PlanningError("start_invalid")
        if np.any(np.all(goals == start, axis=1)):
            return _resting_plan(start)
        goals = goals[[checker.point(q) for q in goals]]
        if not len(goals):
            raise PlanningError("goal_invalid")
        in_step, at_best = _straight_durations(
            start, goals, velocity_limits, acceleration_limits
        )
        lower_bound = at_best.min()
        # The goals whose straight line is still to be tried, fastest first.
        lines = list(np.argsort(in_step, kind="stable"))
        retries = 0
        while True:
            if lines:
                line = lines.pop(0)
                if not checker.segment(start, goals[line], first_is_known=True):
                    continue
                path = [start, goals[line]]
            else:
                path = _search(start, goals, checker, lower, upper, rng)
            # Smoothing only replaces parts of a checked path by checked
            # geometry, so its own earlier deadline merely ends it.
            now = time.monotonic()
            left = deadline - now
            smoother = _Checker(is_valid, checker.max_joint_step, now + left / 4)
            path = _drop_repeated_points(_shorten(path, smoother, rng))
            waypoints = np.array(path)
            # Every corner that is not rounded is a full stop, so shortening must
            # not use up the time for this.
            smoother.deadline = now + left / 2
            pieces = _build_curve(waypoints, _round_corners(waypoints, smoother))
            if checker.expired():
                raise _DeadlinePassed
            batches = _time_curve(
                pieces, velocity_limits, acceleration_limits, sample_period
            )
            # A search may stop a hair short of its goal, so look up which it was.
            reached = np.abs(goals - path[-1]).max(axis=1).argmin()
            plan = _checked_plan(
                waypoints, batches, start, goals[reached], lower, upper, checker
            )
            if plan is not None:
                confirmed += 1
                if best is None or plan.times[-1] < best.times[-1]:
                    best = plan
                # Timing can make a short move much slower than in_step, so
                # another straight line may still beat the best.
                lines = [i for i in lines if in_step[i] < best.times[-1] * (1 - 1e-9)]
                # Only the actual timed motion can establish that no search could
                # improve it. The timing grid alone costs about 0.01 %.
                if confirmed == attempts or best.times[-1] <= lower_bound * 1.001:
                    return best
            else:
                # The timing is deterministic, so the same path would give the
                # same rejected samples: the next one is another line or a search.
                # Another path at the same step is often enough, and finer steps
                # cost more checks, so only every second retry halves the step.
                retries += 1
                checker.max_joint_step = max_joint_step / 2 ** min(
                    retries // 2, _STEP_HALVINGS
                )
    except _DeadlinePassed:
        if best is None:
            raise PlanningError("timeout") from None
        return best


# ---------------------------------------------------------------------------
# Arguments
# ---------------------------------------------------------------------------


def _vector(value: np.ndarray, name: str, size: Optional[int] = None) -> np.ndarray:
    """Finite float64 copy of ``value`` with shape (size,)."""
    array = np.array(value, dtype=np.float64)
    if array.ndim != 1 or array.size == 0 or (size is not None and array.size != size):
        expected = "(n,)" if size is None else f"({size},)"
        raise ValueError(f"{name} must have shape {expected}, got {array.shape}")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must be finite")
    return array


def _goal_rows(goal: np.ndarray, size: int) -> np.ndarray:
    """Finite float64 copy of ``goal``, (n,) or (m, n), as (m, size) rows."""
    goals = np.array(goal, dtype=np.float64)
    if goals.ndim == 1:
        goals = goals[None]
    if goals.ndim != 2 or len(goals) == 0 or goals.shape[1] != size:
        raise ValueError(
            f"goal must have shape ({size},) or (m, {size}), got {np.shape(goal)}"
        )
    if not np.all(np.isfinite(goals)):
        raise ValueError("goal must be finite")
    return goals


def _joint_bounds(
    joint_limits: Sequence[Tuple[float, float]], size: int
) -> Tuple[np.ndarray, np.ndarray]:
    """Lower and upper joint limits, each (size,), rad."""
    bounds = np.array(joint_limits, dtype=np.float64)
    if bounds.shape != (size, 2) or not np.all(np.isfinite(bounds)):
        raise ValueError(f"joint_limits must be {size} finite (lower, upper) pairs")
    if np.any(bounds[:, 0] > bounds[:, 1]):
        raise ValueError("joint_limits: lower limit above upper limit")
    with np.errstate(over="ignore"):
        if not np.all(np.isfinite(bounds[:, 1] - bounds[:, 0])):
            raise ValueError("joint_limits: range too large to sample")
    return bounds[:, 0], bounds[:, 1]


def _resting_plan(configuration: np.ndarray) -> MotionPlan:
    """The plan for not moving: one sample at time 0."""
    at_rest = np.zeros((1, configuration.size))
    return MotionPlan(
        waypoints=configuration[None].copy(),
        times=np.zeros(1),
        positions=configuration[None].copy(),
        velocities=at_rest,
        accelerations=at_rest.copy(),
    )


def _straight_durations(
    start: np.ndarray,
    goals: np.ndarray,
    velocity_limits: np.ndarray,
    acceleration_limits: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Shortest rest-to-rest durations (m,) from ``start`` to each goal, s.

    The first is for the straight line, where the joints move in step. The second
    is what the slowest joint needs on its own, which no path can beat. They
    differ when different joints limit the speed and the acceleration.
    """

    def duration(cruise: np.ndarray, ramp: np.ndarray) -> np.ndarray:
        # cruise = distance / speed, s; ramp = distance / acceleration, s^2.
        return np.where(cruise**2 > ramp, cruise + ramp / cruise, 2 * np.sqrt(ramp))

    # Both branches are computed, also where only one of them is defined, and
    # absurdly small limits give infinity.
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        distance = np.abs(goals - start)
        cruise, ramp = distance / velocity_limits, distance / acceleration_limits
        return (
            duration(cruise.max(axis=1), ramp.max(axis=1)),
            duration(cruise, ramp).max(axis=1),
        )


# ---------------------------------------------------------------------------
# Validity checks
# ---------------------------------------------------------------------------


class _DeadlinePassed(Exception):
    """Raised instead of calling ``is_valid`` once time is up."""


class _Checker:
    """The caller's ``is_valid``, with the deadline and the check resolution."""

    def __init__(
        self,
        is_valid: Callable[[np.ndarray], bool],
        max_joint_step: float,
        deadline: float,
    ) -> None:
        self.is_valid = is_valid
        self.max_joint_step = max_joint_step
        self.deadline = deadline  # on the time.monotonic() clock, s

    def expired(self) -> bool:
        return time.monotonic() >= self.deadline

    def point(self, configuration: np.ndarray) -> bool:
        if self.expired():
            raise _DeadlinePassed
        return bool(self.is_valid(configuration.copy()))

    def step_count(self, joint_travel: float) -> int:
        """Steps needed so that no joint moves more than ``max_joint_step``."""
        return max(1, int(np.ceil(joint_travel / self.max_joint_step)))

    def segment(
        self, a: np.ndarray, b: np.ndarray, first_is_known: bool = False
    ) -> bool:
        """Whether the straight line from ``a`` to ``b`` is free.

        ``first_is_known`` skips ``a`` when it has passed the check before.
        """
        steps = self.step_count(np.abs(b - a).max())
        # One at a time: a tiny step must end at the deadline, not out of memory.
        return all(
            self.point(b if i == steps else a + (b - a) * (i / steps))
            for i in range(int(first_is_known), steps + 1)
        )

    def piece(self, piece: "_Piece") -> bool:
        """Whether a piece of the curve is free."""
        # q' is linear in s, so no joint is faster inside than at an end.
        fastest = np.maximum(np.abs(piece.dq0), np.abs(piece.dq(piece.length))).max()
        steps = self.step_count(piece.length * fastest)
        return all(
            self.point(piece.q(piece.length * (i / steps))) for i in range(steps + 1)
        )


# ---------------------------------------------------------------------------
# Search
# ---------------------------------------------------------------------------


class _Tree:
    """A search tree of configurations that are connected by checked edges."""

    def __init__(self, roots: np.ndarray) -> None:
        self._nodes = np.empty((max(64, len(roots)), roots.shape[1]))
        self._nodes[: len(roots)] = roots
        self._parents = [-1] * len(roots)

    def node(self, index: int) -> np.ndarray:
        return self._nodes[index].copy()

    def nearest(self, target: np.ndarray) -> int:
        offsets = self._nodes[: len(self._parents)] - target
        return int(np.einsum("ij,ij->i", offsets, offsets).argmin())

    def add(self, configuration: np.ndarray, parent: int) -> int:
        index = len(self._parents)
        if index == len(self._nodes):
            self._nodes = np.concatenate([self._nodes, np.empty_like(self._nodes)])
        self._nodes[index] = configuration
        self._parents.append(parent)
        return index

    def path_from_root(self, index: int) -> List[np.ndarray]:
        path = []
        while index >= 0:
            path.append(self.node(index))
            index = self._parents[index]
        return path[::-1]

    def extend(
        self, index: int, target: np.ndarray, checker: _Checker
    ) -> Tuple[Optional[int], bool]:
        """Grow one step from node ``index`` towards ``target``.

        Returns the new node (None if blocked) and whether it is the target.
        """
        origin = self.node(index)
        distance = np.linalg.norm(target - origin)
        if distance < _SAME_POINT:
            return index, True
        reached = bool(distance <= _TREE_STEP)
        new = target
        if not reached:
            new = origin + (target - origin) * (_TREE_STEP / distance)
        if not checker.segment(origin, new, first_is_known=True):
            return None, False
        return self.add(new, index), reached


def _search(
    start: np.ndarray,
    goals: np.ndarray,
    checker: _Checker,
    lower: np.ndarray,
    upper: np.ndarray,
    rng: np.random.Generator,
) -> List[np.ndarray]:
    """RRT-Connect. Runs until the trees meet or the deadline passes.

    The goal tree has every row of ``goals`` (m, n) as a root.
    """
    start_tree, goal_tree = _Tree(start[None]), _Tree(goals)
    growing, connecting = start_tree, goal_tree
    while True:
        # Also stops a search whose samples no longer lead to any check.
        if checker.expired():
            raise _DeadlinePassed
        sample = rng.uniform(lower, upper)
        new, _ = growing.extend(growing.nearest(sample), sample, checker)
        if new is not None:
            target = growing.node(new)
            index, reached = connecting.nearest(target), False
            while index is not None and not reached:
                index, reached = connecting.extend(index, target, checker)
            if reached:
                ends = {growing: new, connecting: index}
                from_start = start_tree.path_from_root(ends[start_tree])
                from_goal = goal_tree.path_from_root(ends[goal_tree])
                # Both end in the meeting point; keep it once.
                return from_start + from_goal[::-1][1:]
        growing, connecting = connecting, growing


def _shorten(
    path: List[np.ndarray], checker: _Checker, rng: np.random.Generator
) -> List[np.ndarray]:
    """Replace stretches between random points of the path by straight lines."""
    try:
        for _ in range(_SHORTCUT_ATTEMPTS):
            if len(path) < 3:
                break
            lengths = np.linalg.norm(np.diff(path, axis=0), axis=1)
            at_waypoint = np.concatenate([[0.0], np.cumsum(lengths)])
            cuts = np.sort(rng.uniform(0.0, at_waypoint[-1], 2))
            first, last = np.minimum(
                np.searchsorted(at_waypoint, cuts, side="right") - 1, len(path) - 2
            )
            if first == last:
                continue
            a, b = (
                path[i] + (path[i + 1] - path[i]) * (s - at_waypoint[i]) / lengths[i]
                for i, s in zip((first, last), cuts)
            )
            if checker.segment(a, b):
                path = path[: first + 1] + [a, b] + path[last + 1 :]
    except _DeadlinePassed:
        pass  # the path as it is now has been checked
    return path


def _drop_repeated_points(path: List[np.ndarray]) -> List[np.ndarray]:
    """Merge neighbouring waypoints that coincide, which have no direction.

    Only neighbours: dropping a point for matching one further along would join
    two points by a line that was never checked.
    """
    kept = [path[0]]
    for point in path[1:-1]:
        if np.abs(point - kept[-1]).max() > _SAME_POINT:
            kept.append(point)
    while len(kept) > 1 and np.abs(kept[-1] - path[-1]).max() <= _SAME_POINT:
        kept.pop()
    return kept + [path[-1]]


# ---------------------------------------------------------------------------
# Geometry
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _Piece:
    """Part of the path: q(s) = q0 + dq0 s + ddq s^2 / 2 for 0 <= s <= length."""

    q0: np.ndarray  # (n,) rad
    dq0: np.ndarray  # (n,) dq/ds at s = 0; a unit vector
    ddq: np.ndarray  # (n,) d2q/ds2, constant, 1/rad
    length: float  # rad
    stops_at_end: bool

    def q(self, s: float) -> np.ndarray:
        return self.q0 + self.dq0 * s + self.ddq * s**2 / 2

    def dq(self, s: float) -> np.ndarray:
        return self.dq0 + self.ddq * s


def _directions(waypoints: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Unit directions (m - 1, n) and lengths (m - 1,) of the segments."""
    segments = np.diff(waypoints, axis=0)
    lengths = np.linalg.norm(segments, axis=1)
    return segments / lengths[:, None], lengths


def _corner(
    point: np.ndarray, u_in: np.ndarray, u_out: np.ndarray, radius: float
) -> _Piece:
    """Parabola from ``radius`` before the waypoint to ``radius`` after it."""
    return _Piece(
        q0=point - u_in * radius,
        dq0=u_in,
        ddq=(u_out - u_in) / (2 * radius),
        length=2 * radius,
        stops_at_end=False,
    )


def _build_curve(waypoints: np.ndarray, radii: np.ndarray) -> List[_Piece]:
    """Straight pieces and parabolic corners along ``waypoints`` (m, n).

    ``radii`` (m,) is the distance from waypoint i at which its parabola starts
    and ends; 0 means a sharp corner with a full stop. The first and last are 0.
    """
    directions, lengths = _directions(waypoints)
    pieces = []
    for i, (u, length) in enumerate(zip(directions, lengths)):
        before, after = radii[i], radii[i + 1]
        straight = length - before - after
        # Nothing is left between two corners that each use half the segment.
        if straight > 1e-12 or before == after == 0:
            pieces.append(
                _Piece(
                    q0=waypoints[i] + u * before,
                    dq0=u,
                    ddq=np.zeros_like(u),
                    length=straight,
                    stops_at_end=bool(after == 0),
                )
            )
        if after > 0:
            pieces.append(_corner(waypoints[i + 1], u, directions[i + 1], after))
    return pieces


def _round_corners(waypoints: np.ndarray, checker: _Checker) -> np.ndarray:
    """The largest radius (m,) at each waypoint whose parabola passes the check."""
    directions, lengths = _directions(waypoints)
    radii = np.zeros(len(waypoints))
    try:
        for i in range(1, len(waypoints) - 1):
            radius = min(lengths[i - 1], lengths[i]) / 2
            for _ in range(_CORNER_ATTEMPTS):
                parabola = _corner(
                    waypoints[i], directions[i - 1], directions[i], radius
                )
                if checker.piece(parabola):
                    radii[i] = radius
                    break
                radius /= 2
    except _DeadlinePassed:
        pass  # the remaining corners stay sharp, on the checked segments
    return radii


# ---------------------------------------------------------------------------
# Timing
#
# The path is cut into intervals of constant s''. With x = s'^2, which is then
# linear in s, the joint acceleration q' s'' + q'' x is linear in s too, so the
# limits hold everywhere if they hold at both ends of every interval.
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _Intervals:
    """The curve cut into N intervals; arrays are (N,) or (N, n)."""

    length: np.ndarray
    q0: np.ndarray  # position at the start of the interval
    dq0: np.ndarray  # dq/ds at the start
    dq1: np.ndarray  # dq/ds at the end
    ddq: np.ndarray
    stops_at_end: np.ndarray


def _cut_into_intervals(pieces: List[_Piece]) -> _Intervals:
    columns: Tuple[list, ...] = ([], [], [], [], [], [])
    for piece in pieces:
        # Even, so that a short move from stop to stop can peak at a boundary in
        # the middle; a single interval between two stops could never move.
        count = 2 * max(1, int(np.ceil(piece.length / _TIMING_STEP / 2)))
        h = piece.length / count
        for j in range(count):
            values = (
                h,
                piece.q(j * h),
                piece.dq(j * h),
                piece.dq((j + 1) * h),
                piece.ddq,
                piece.stops_at_end and j == count - 1,
            )
            for column, value in zip(columns, values):
                column.append(value)
    return _Intervals(*(np.array(column) for column in columns))


def _speed_limit(intervals: _Intervals, velocity_limits: np.ndarray) -> np.ndarray:
    """Largest x = s'^2 at each of the N + 1 boundaries from the joint speeds."""
    fastest = np.maximum(np.abs(intervals.dq0), np.abs(intervals.dq1))
    with np.errstate(divide="ignore", over="ignore"):
        per_interval = ((velocity_limits / fastest) ** 2).min(axis=1)
    limit = np.minimum(
        np.append(per_interval, np.inf), np.insert(per_interval, 0, np.inf)
    )
    limit[0] = 0.0
    limit[1:][intervals.stops_at_end] = 0.0
    return limit


def _acceleration_rows(
    intervals: _Intervals, i: int, acceleration_limits: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Constraints |alpha x0 + beta x1| <= limit of interval ``i``.

    x0 and x1 are s'^2 at its two ends and s'' = (x1 - x0) / (2 length). There
    is one row per joint and end.
    """
    k = 1 / (2 * intervals.length[i])
    a, b, c = intervals.dq0[i], intervals.dq1[i], intervals.ddq[i]
    alpha = np.concatenate([c - a * k, -b * k])
    beta = np.concatenate([a * k, c + b * k])
    return alpha, beta, np.tile(acceleration_limits, 2)


def _uses_x1(beta: np.ndarray, limit: np.ndarray, x1_max: float) -> np.ndarray:
    """Rows in which some x1 in [0, x1_max] changes the constraint noticeably.

    Relative to the limit: a small beta still matters when the limit is small.
    """
    with np.errstate(invalid="ignore", over="ignore"):  # 0 * inf is not used
        return np.abs(beta) * x1_max > _NEGLIGIBLE * limit


def _largest_start(
    alpha: np.ndarray, beta: np.ndarray, limit: np.ndarray, x1_max: float
) -> float:
    """Largest x0 for which some x1 in [0, x1_max] meets every row."""
    in_x1 = _uses_x1(beta, limit, x1_max)
    # Rows without x1 bound x0 directly.
    only_x0 = ~in_x1 & (alpha != 0)
    best = np.min(limit[only_x0] / np.abs(alpha[only_x0]), initial=np.inf)
    # The others are bands low + m x0 <= x1 <= high + m x0; so is [0, x1_max].
    slope = np.append(-alpha[in_x1] / beta[in_x1], 0.0)
    half = limit[in_x1] / np.abs(beta[in_x1])
    low = np.append(-half, 0.0)
    high = np.append(half, x1_max)
    # An x1 exists iff every lower edge is below every upper edge.
    closing = slope[:, None] - slope[None, :]
    gap = high[None, :] - low[:, None]
    narrows = closing > 0
    return float(min(best, np.min(gap[narrows] / closing[narrows], initial=np.inf)))


def _largest_end(
    alpha: np.ndarray, beta: np.ndarray, limit: np.ndarray, x0: float, x1_max: float
) -> float:
    """Largest x1 that meets every row for this x0, if it is at most x1_max."""
    in_x1 = _uses_x1(beta, limit, x1_max)
    upper = (limit[in_x1] / np.abs(beta[in_x1])) - alpha[in_x1] / beta[in_x1] * x0
    return float(np.min(upper, initial=np.inf))


def _speed_profile(
    pieces: List[_Piece],
    velocity_limits: np.ndarray,
    acceleration_limits: np.ndarray,
) -> Tuple[_Intervals, np.ndarray]:
    """The intervals and the fastest x = s'^2 at their N + 1 boundaries."""
    intervals = _cut_into_intervals(pieces)
    count = len(intervals.length)
    rows = [_acceleration_rows(intervals, i, acceleration_limits) for i in range(count)]
    # Backward: the fastest speed from which the rest can still be driven.
    reachable = _speed_limit(intervals, velocity_limits)
    for i in range(count - 1, -1, -1):
        reachable[i] = min(reachable[i], _largest_start(*rows[i], reachable[i + 1]))
    # Forward: accelerate as hard as that allows.
    x = np.zeros(count + 1)
    for i in range(count):
        fastest = _largest_end(*rows[i], x[i], reachable[i + 1])
        x[i + 1] = max(0.0, min(reachable[i + 1], fastest))
    return intervals, x


_Batch = Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, bool]


def _checked_plan(
    waypoints: np.ndarray,
    batches: Iterator[_Batch],
    start: np.ndarray,
    goal: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    checker: _Checker,
) -> Optional[MotionPlan]:
    """Keep only confirmed samples, stopping on the first blocked position."""
    accepted = []
    for times, positions, velocities, accelerations, last in batches:
        # Check the exact values returned, including clipped limits and endpoints.
        np.clip(positions, lower, upper, out=positions)
        if not accepted:
            positions[0] = start
        if last:
            positions[-1] = goal
        if not all(checker.point(q) for q in positions):
            return None
        accepted.append((times, positions, velocities, accelerations))
    if len(accepted) == 1:
        return MotionPlan(waypoints, *accepted[0])
    return MotionPlan(waypoints, *(np.concatenate(col) for col in zip(*accepted)))


def _time_curve(
    pieces: List[_Piece],
    velocity_limits: np.ndarray,
    acceleration_limits: np.ndarray,
    sample_period: float,
) -> Iterator[_Batch]:
    """Yield timed samples in bounded batches, including each full stop once."""
    intervals, x = _speed_profile(pieces, velocity_limits, acceleration_limits)
    speed = np.sqrt(x)
    duration = 2 * intervals.length / (speed[:-1] + speed[1:])
    at_boundary = np.concatenate([[0.0], np.cumsum(duration)])

    stops = np.concatenate([[0.0], at_boundary[1:][intervals.stops_at_end]])
    for begin, end in zip(stops, stops[1:]):
        count = max(1, int(np.ceil((end - begin) / sample_period)))
        step = (end - begin) / count
        for first in range(0 if begin == 0 else 1, count + 1, _SAMPLE_BATCH):
            stop = min(first + _SAMPLE_BATCH, count + 1)
            times = begin + step * np.arange(first, stop, dtype=np.float64)
            if stop == count + 1:
                times[-1] = end
            last = stop == count + 1 and end == stops[-1]
            i = np.minimum(
                np.searchsorted(at_boundary, times, side="right") - 1, len(duration) - 1
            )
            tau = times - at_boundary[i]
            s_ddot = (x[i + 1] - x[i]) / (2 * intervals.length[i])
            s_dot = speed[i] + s_ddot * tau
            s = np.clip(speed[i] * tau + s_ddot * tau**2 / 2, 0.0, intervals.length[i])

            s, s_dot, s_ddot = s[:, None], s_dot[:, None], s_ddot[:, None]
            dq0, ddq = intervals.dq0[i], intervals.ddq[i]
            tangent = dq0 + ddq * s
            positions = intervals.q0[i] + dq0 * s + ddq * s**2 / 2
            velocities = tangent * s_dot
            if last:
                velocities[-1] = 0.0  # remove rounding error at rest
            accelerations = tangent * s_ddot + ddq * s_dot**2
            yield times, positions, velocities, accelerations, last
