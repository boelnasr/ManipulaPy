#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Tests for ManipulaPy.motion_planner.

Ground truth (distances to obstacles, joint speeds and accelerations, which
configurations were accepted) is computed here, not by the planner's helpers.

Copyright (c) 2025 Mohamed Aboelnasr
Licensed under the GNU Affero General Public License v3.0 or later (AGPL-3.0-or-later)
"""

import subprocess
import sys
import time

import numpy as np
import pytest

from ManipulaPy import motion_planner
from ManipulaPy.motion_planner import MotionPlan, PlanningError, plan_motion

# Panda joint velocity (rad/s) and acceleration (rad/s^2) limits.
VELOCITY = np.array([2.175] * 4 + [2.61] * 3)
ACCELERATION = np.array([3.75, 1.875, 2.5, 3.125, 3.75, 5.0, 5.0])

STEP = 0.05  # rad, the planner's default max_joint_step
WITHIN = 1 + 1e-6

# ---------------------------------------------------------------------------
# A planar two-link arm and a round obstacle
# ---------------------------------------------------------------------------

LINK = 0.5  # m, both links
CENTRE = np.array([0.75, 0.0])  # m
RADIUS = 0.1  # m
# Half a step of both joints moves the tip, the fastest point of the arm, by at
# most this much.
MARGIN = STEP / 2 * (2 * LINK) + STEP / 2 * LINK
ARM = {
    "joint_limits": [(-np.pi, np.pi), (-2.8, 2.8)],
    "velocity_limits": np.array([2.0, 2.0]),
    "acceleration_limits": np.array([4.0, 4.0]),
}
ARM_START = np.array([-1.0, 0.0])
ARM_GOAL = np.array([1.0, 0.0])


def distance_to_segment(point, a, b):
    along = np.clip((point - a) @ (b - a) / ((b - a) @ (b - a)), 0.0, 1.0)
    return np.linalg.norm(point - a - along * (b - a))


def clearance(q):
    """Distance from the arm to the obstacle's surface, m."""
    elbow = LINK * np.array([np.cos(q[0]), np.sin(q[0])])
    tip = elbow + LINK * np.array([np.cos(q[0] + q[1]), np.sin(q[0] + q[1])])
    return (
        min(
            distance_to_segment(CENTRE, np.zeros(2), elbow),
            distance_to_segment(CENTRE, elbow, tip),
        )
        - RADIUS
    )


def arm_is_valid(q):
    return clearance(q) > MARGIN


def densify(positions, step):
    """Samples with linear fill-in so that no joint moves more than ``step``."""
    out = [positions[:1]]
    for a, b in zip(positions, positions[1:]):
        count = max(1, int(np.ceil(np.abs(b - a).max() / step)))
        out.append(np.linspace(a, b, count + 1)[1:])
    return np.concatenate(out)


class Recorder:
    """A check that remembers every configuration it accepted."""

    def __init__(self, is_valid):
        self.is_valid = is_valid
        self.accepted = []
        self.calls = 0

    def __call__(self, q):
        self.calls += 1
        valid = self.is_valid(q)
        if valid:
            self.accepted.append(q.copy())
        return valid


def assert_on_checked_geometry(plan, recorder):
    # Without the final check, which would make every sample accepted by itself.
    accepted = np.array(recorder.accepted[: -len(plan.positions)])
    for q in plan.positions:
        assert np.abs(accepted - q).max(axis=1).min() <= STEP / 2 + 1e-9


def assert_well_formed(plan, start, goal, velocity, acceleration):
    np.testing.assert_array_equal(plan.positions[0], start)
    np.testing.assert_array_equal(plan.positions[-1], goal)
    assert plan.times[0] == 0 and np.all(np.diff(plan.times) > 0)
    assert np.all(plan.velocities[0] == 0) and np.all(plan.velocities[-1] == 0)
    assert np.all(np.abs(plan.velocities) <= velocity * WITHIN)
    assert np.all(np.abs(plan.accelerations) <= acceleration * WITHIN)


# ---------------------------------------------------------------------------
# Geometry
# ---------------------------------------------------------------------------


def random_waypoints(rng, joints=7, segments=(2, 14), lengths=(0.05, 0.6)):
    """A wandering path with the given range of segment lengths, rad."""
    heading = rng.normal(size=joints)
    heading /= np.linalg.norm(heading)
    points = [rng.uniform(-1, 1, joints)]
    for _ in range(rng.integers(*segments)):
        step = heading + rng.normal(size=joints) * 0.35
        points.append(points[-1] + step / np.linalg.norm(step) * rng.uniform(*lengths))
    return np.array(points)


def rounded(waypoints, fraction):
    """Radii as a fraction of half the shorter neighbouring segment."""
    lengths = np.linalg.norm(np.diff(waypoints, axis=0), axis=1)
    radii = np.zeros(len(waypoints))
    radii[1:-1] = fraction * np.minimum(lengths[:-1], lengths[1:]) / 2
    return radii


def at_end(piece):
    """Position and direction at the end of a piece."""
    s = piece.length
    return piece.q0 + piece.dq0 * s + piece.ddq * s**2 / 2, piece.dq0 + piece.ddq * s


def test_rounded_corner_is_tangent_continuous():
    rng = np.random.default_rng(0)
    for _ in range(20):
        waypoints = random_waypoints(rng)
        pieces = motion_planner._build_curve(waypoints, rounded(waypoints, 1.0))
        np.testing.assert_allclose(pieces[0].q0, waypoints[0], atol=1e-12)
        np.testing.assert_allclose(at_end(pieces[-1])[0], waypoints[-1], atol=1e-12)
        for before, after in zip(pieces, pieces[1:]):
            position, direction = at_end(before)
            np.testing.assert_allclose(position, after.q0, atol=1e-12)
            np.testing.assert_allclose(direction, after.dq0, atol=1e-12)
            assert np.linalg.norm(direction) == pytest.approx(1.0, abs=1e-12)


def test_corner_never_leaves_the_path_by_more_than_half_the_radius():
    rng = np.random.default_rng(1)
    for _ in range(20):
        waypoints = random_waypoints(rng)
        radii = rounded(waypoints, 1.0)
        for piece in motion_planner._build_curve(waypoints, radii):
            if not np.any(piece.ddq):
                continue
            for s in np.linspace(0, piece.length, 50):
                q = piece.q0 + piece.dq0 * s + piece.ddq * s**2 / 2
                off = min(
                    distance_to_segment(q, a, b)
                    for a, b in zip(waypoints, waypoints[1:])
                )
                assert off <= piece.length / 4 + 1e-12  # length is 2 radius


def checked_points(check, *shape):
    """The configurations ``_Checker.<check>`` asks about, at the default step."""
    recorder = Recorder(lambda q: True)
    checker = motion_planner._Checker(recorder, STEP, time.monotonic() + 60)
    assert getattr(checker, check)(*shape)
    return np.array(recorder.accepted)


def test_check_points_are_at_most_a_step_apart_and_include_both_ends():
    a, b = np.array([0.1, -0.3]), np.array([0.83, 0.111])
    points = checked_points("segment", a, b)
    np.testing.assert_array_equal(points[[0, -1]], [a, b])
    assert np.abs(np.diff(points, axis=0)).max() <= STEP

    # A corner whose fastest joint is faster at its end than at its start.
    piece = motion_planner._corner(
        np.zeros(2), np.array([0.6, 0.8]), np.array([1.0, 0.0]), 0.5
    )
    points = checked_points("piece", piece)
    np.testing.assert_array_equal(
        points[[0, -1]], [piece.q(0.0), piece.q(piece.length)]
    )
    assert np.abs(np.diff(points, axis=0)).max() <= STEP + 1e-12


def test_only_neighbouring_waypoints_are_merged():
    def merged(path):
        return motion_planner._drop_repeated_points(list(np.array(path)))

    # The goal is passed once before the end; dropping that visit would join
    # (1, 0) to (0, 1) by a line that was never checked.
    revisit = [[0, 0], [1, 0], [1, 1], [0, 1], [1, 1]]
    np.testing.assert_array_equal(merged(revisit), revisit)

    path = [[0, 0], [0, 1e-12], [0.5, 0], [0.5, 1e-3], [1, 1 - 1e-12], [1, 1]]
    np.testing.assert_array_equal(merged(path), [[0, 0], [0.5, 0], [0.5, 1e-3], [1, 1]])


# ---------------------------------------------------------------------------
# Timing
# ---------------------------------------------------------------------------


def peak_ratios(waypoints, radii):
    """Highest speed and acceleration over their limits, densely per interval."""
    pieces = motion_planner._build_curve(waypoints, radii)
    intervals, x = motion_planner._speed_profile(pieces, VELOCITY, ACCELERATION)
    at_interval = np.concatenate([[0.0], np.cumsum(intervals.length)])
    at_piece = np.cumsum([0.0] + [piece.length for piece in pieces])
    assert at_interval[-1] == pytest.approx(at_piece[-1])

    speed_ratio = acceleration_ratio = 0.0
    fraction = np.linspace(0, 1, 9)[:, None]
    for i, (begin, end) in enumerate(zip(at_interval, at_interval[1:])):
        index = np.searchsorted(at_piece, (begin + end) / 2) - 1
        piece = pieces[index]
        s = begin - at_piece[index] + (end - begin) * fraction
        tangent = piece.dq0 + piece.ddq * s
        square = x[i] + (x[i + 1] - x[i]) * fraction  # s'^2
        s_ddot = (x[i + 1] - x[i]) / (2 * (end - begin))
        velocity = tangent * np.sqrt(square)
        acceleration = tangent * s_ddot + piece.ddq * square
        speed_ratio = max(speed_ratio, (np.abs(velocity) / VELOCITY).max())
        acceleration_ratio = max(
            acceleration_ratio, (np.abs(acceleration) / ACCELERATION).max()
        )
    assert x[0] == 0 and x[-1] == 0
    return speed_ratio, acceleration_ratio


def test_limits_hold_everywhere():
    rng = np.random.default_rng(2)
    for trial in range(50):
        waypoints = random_waypoints(rng)
        radii = rounded(waypoints, (0.0, 0.25, 1.0)[trial % 3])
        speed, acceleration = peak_ratios(waypoints, radii)
        assert speed <= WITHIN and acceleration <= WITHIN

    fastest = 0.0
    for _ in range(10):
        waypoints = random_waypoints(rng, segments=(1, 4), lengths=(4.0, 6.0))
        speed, acceleration = peak_ratios(waypoints, rounded(waypoints, 1.0))
        assert speed <= WITHIN and acceleration <= WITHIN
        fastest = max(fastest, speed)
    assert fastest >= 0.99


def time_waypoints(waypoints, radii, velocity, acceleration, period=0.01):
    pieces = motion_planner._build_curve(np.array(waypoints, dtype=float), radii)
    batches = motion_planner._time_curve(
        pieces, np.asarray(velocity), np.asarray(acceleration), period
    )
    return tuple(np.concatenate(col) for col in zip(*(batch[:4] for batch in batches)))


@pytest.mark.parametrize(
    "distance, v, a",
    [
        (2.0, 1.0, 2.0),
        (0.1, 1.0, 2.0),
        (5.0, 2.0, 1.0),
        (0.001, 1.0, 1.0),
        (0.05, 2.175, 3.75),  # the fastest point must not fall inside an interval
    ],
)
def test_single_joint_move_matches_the_textbook_time(distance, v, a):
    times, *_ = time_waypoints([[0], [distance]], np.zeros(2), [v], [a])
    trapezoid = distance >= v**2 / a
    expected = distance / v + v / a if trapezoid else 2 * np.sqrt(distance / a)
    assert times[-1] == pytest.approx(expected, rel=0.01)


def test_integrated_velocity_reproduces_positions():
    rng = np.random.default_rng(3)
    for _ in range(10):
        waypoints = random_waypoints(rng)
        times, positions, velocities, _ = time_waypoints(
            waypoints, rounded(waypoints, 1.0), VELOCITY, ACCELERATION, 0.002
        )
        steps = np.diff(times)
        assert steps.max() <= 0.002 * WITHIN
        travelled = np.cumsum(
            (velocities[1:] + velocities[:-1]) / 2 * steps[:, None], axis=0
        )
        np.testing.assert_allclose(positions[0] + travelled, positions[1:], atol=1e-3)


def test_stops_at_sharp_corner_and_at_both_ends():
    times, positions, velocities, _ = time_waypoints(
        [[0, 0], [1, 0], [1, 1]], np.zeros(3), [1, 1], [2, 2]
    )
    corner = np.flatnonzero(np.all(positions == [1, 0], axis=1))
    assert corner.size == 1
    np.testing.assert_array_equal(velocities[corner[0]], 0)
    np.testing.assert_array_equal(velocities[0], 0)
    np.testing.assert_array_equal(velocities[-1], 0)
    assert np.all(np.diff(times) <= 0.01 * WITHIN)


@pytest.mark.parametrize("radius", [0.0, 0.3])
def test_reversing_path_is_timed(radius):
    times, positions, velocities, accelerations = time_waypoints(
        [[0], [1], [0.2]], np.array([0, radius, 0]), [1], [2]
    )
    assert np.isfinite(times[-1]) and times[-1] > 1.0
    assert np.all(np.abs(velocities) <= 1 * WITHIN)
    assert np.all(np.abs(accelerations) <= 2 * WITHIN)
    assert positions[-1, 0] == pytest.approx(0.2)
    # A rounded reversal turns around half a radius short of the waypoint.
    assert positions.max() == pytest.approx(1 - radius / 2, abs=1e-3)


def test_joint_that_does_not_move():
    waypoints = [[0, 0.5, 0], [1, 0.5, 0], [1, 0.5, 1]]
    times, positions, velocities, accelerations = time_waypoints(
        waypoints, np.array([0, 0.4, 0]), [1, 1, 1], [2, 2, 2]
    )
    assert np.all(positions[:, 1] == 0.5)
    assert np.all(velocities[:, 1] == 0) and np.all(accelerations[:, 1] == 0)


# ---------------------------------------------------------------------------
# Corners next to obstacles
# ---------------------------------------------------------------------------

L_SHAPE = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]])


def blocked_inside_corner(depth):
    """Blocks the square that lies ``depth`` inside the corner of L_SHAPE."""
    return lambda q: not (1 - q[0] > depth and q[1] > depth)


def round_corners(is_valid):
    checker = motion_planner._Checker(is_valid, STEP, time.monotonic() + 60)
    return motion_planner._round_corners(L_SHAPE, checker)


def test_blocked_corner_is_rounded_less():
    assert round_corners(lambda q: True)[1] == 0.5
    # A parabola with radius d reaches d/4 inside: 0.125, then 0.0625.
    assert round_corners(blocked_inside_corner(0.07))[1] == 0.25


def test_corner_that_cannot_be_rounded_stops():
    radii = round_corners(blocked_inside_corner(1e-9))
    assert radii[1] == 0
    _, positions, velocities, _ = time_waypoints(L_SHAPE, radii, [1, 1], [2, 2])
    corner = np.flatnonzero(np.all(positions == L_SHAPE[1], axis=1))
    np.testing.assert_array_equal(velocities[corner], [[0, 0]])


# ---------------------------------------------------------------------------
# Search and the public function
# ---------------------------------------------------------------------------


def test_detour_around_round_obstacle():
    straight = np.linspace(ARM_START, ARM_GOAL, 201)
    assert min(clearance(q) for q in straight) < 0
    assert arm_is_valid(ARM_START) and arm_is_valid(ARM_GOAL)

    for seed in range(20):
        plan = plan_motion(ARM_START, ARM_GOAL, arm_is_valid, seed=seed, **ARM)
        assert_well_formed(
            plan,
            ARM_START,
            ARM_GOAL,
            ARM["velocity_limits"],
            ARM["acceleration_limits"],
        )
        assert min(clearance(q) for q in densify(plan.positions, STEP / 10)) > 0
        assert len(plan.waypoints) >= 3


def test_every_sample_lies_on_checked_geometry():
    for seed in range(5):
        recorder = Recorder(arm_is_valid)
        plan = plan_motion(ARM_START, ARM_GOAL, recorder, seed=seed, **ARM)
        assert_on_checked_geometry(plan, recorder)


def plan_line(start, goal, is_valid, **overrides):
    """plan_motion in a box of +-2 rad with unit speed and acceleration 2."""
    size = len(start)
    options = {
        "joint_limits": [(-2.0, 2.0)] * size,
        "velocity_limits": np.ones(size),
        "acceleration_limits": np.full(size, 2.0),
        "seed": 0,
    }
    options.update(overrides)
    return plan_motion(start, goal, is_valid, **options)


@pytest.mark.parametrize(
    "blocked, reason", [(0.0, "start_invalid"), (1.0, "goal_invalid")]
)
def test_blocked_start_or_goal(blocked, reason):
    with pytest.raises(PlanningError) as error:
        plan_line([0.0, 0.0], [1.0, 0.0], lambda q: abs(q[0] - blocked) > 0.1)
    assert error.value.reason == reason


def test_sealed_goal_times_out():
    goal = np.array([1.0, 1.0])
    began = time.perf_counter()
    with pytest.raises(PlanningError) as error:
        plan_line(
            [-1.0, -1.0],
            goal,
            lambda q: not 0.2 < np.linalg.norm(q - goal) < 0.6,
            timeout=0.5,
        )
    assert error.value.reason == "timeout"
    assert time.perf_counter() - began <= 0.5 + 0.2


def test_deadline_during_smoothing_still_returns_a_checked_plan(monkeypatch):
    # A clock that advances by one second per check makes the deadline exact.
    clock = [0]
    monkeypatch.setattr(motion_planner.time, "monotonic", lambda: clock[0])

    def run(timeout):
        clock[0] = 0

        def check(q):
            clock[0] += 1
            return arm_is_valid(q)

        recorder = Recorder(check)
        plan = None
        try:
            plan = plan_motion(
                ARM_START, ARM_GOAL, recorder, seed=4, timeout=timeout, **ARM
            )
        except PlanningError as error:
            assert error.reason == "timeout"
        assert recorder.calls <= timeout  # no check after the deadline
        return plan, recorder

    full, unlimited = run(10**9)
    cut_short = 0
    # Beyond the unlimited count too: smoothing gets only half of the time left,
    # and the longer motion of a cut smoothing has more samples to check.
    for timeout in np.linspace(1, 2 * unlimited.calls, 150).astype(int):
        plan, recorder = run(int(timeout))
        if plan is None:
            continue
        cut_short += not np.array_equal(plan.positions, full.positions)
        assert_on_checked_geometry(plan, recorder)
        assert_well_formed(
            plan,
            ARM_START,
            ARM_GOAL,
            ARM["velocity_limits"],
            ARM["acceleration_limits"],
        )
    assert cut_short >= 10  # the deadline really fell inside the smoothing


def assert_every_sample_accepted(plan, recorder):
    accepted = {q.tobytes() for q in recorder.accepted}
    assert all(q.tobytes() in accepted for q in plan.positions)


def test_every_returned_sample_was_accepted():
    for seed in range(20):
        recorder = Recorder(arm_is_valid)
        plan = plan_motion(ARM_START, ARM_GOAL, recorder, seed=seed, **ARM)
        assert_every_sample_accepted(plan, recorder)


def in_sheet(q, low, high):
    """A sheet 0.02 rad thick in joint 1, between two check points of the line."""
    return bool(abs(q[0] - 0.525) < 0.01 and low < q[1] < high)


@pytest.mark.parametrize("met", ["on the straight line", "on a detour"])
def test_thin_obstacle_hit_by_a_sample_is_avoided(met):
    start, goal = np.array([-1.0, 0.0]), np.array([1.0, 0.0])
    line = np.linspace(start, goal, round(2.0 / STEP) + 1)  # the path checks
    if met == "on the straight line":

        def blocked(q):
            return in_sheet(q, -0.1, 0.1)

        assert not any(blocked(q) for q in line)
        # What would be returned if the path checks were all.
        straight = plan_line(start, goal, lambda q: True)
        assert any(blocked(q) for q in straight.positions)
    else:

        def wall(q):
            return bool(abs(q[0]) < 0.2 and q[1] < 0.5)

        def blocked(q):
            return wall(q) or in_sheet(q, 0.3, 1.2)

        assert any(wall(q) for q in line)
        assert not any(in_sheet(q, 0.3, 1.2) for q in line)

    for seed in range(20):
        plan = plan_line(start, goal, lambda q: not blocked(q), seed=seed)
        assert_well_formed(plan, start, goal, 1.0, 2.0)
        assert not any(blocked(q) for q in plan.positions)


def test_time_is_kept_for_the_final_check(monkeypatch):
    # A clock that advances by one second per check makes the deadline exact.
    clock = [0]
    monkeypatch.setattr(motion_planner.time, "monotonic", lambda: clock[0])
    found = []  # checks made when the search had found its path
    shorten = motion_planner._shorten

    def spy(path, checker, rng):
        found.append(clock[0])
        return shorten(path, checker, rng)

    monkeypatch.setattr(motion_planner, "_shorten", spy)

    def run(start, goal, timeout, is_valid, **options):
        clock[0] = 0

        def check(q):
            clock[0] += 1
            return is_valid(q)

        recorder = Recorder(check)
        try:
            plan = plan_motion(start, goal, recorder, timeout=timeout, **options)
        finally:
            assert recorder.calls <= timeout  # no check after the deadline
        return plan, recorder

    arm = (ARM_START, ARM_GOAL, arm_is_valid)
    full, recorder = run(*arm[:2], 10**9, arm[2], seed=4, **ARM)
    assert len(found) == 1  # no retry
    smoothing = recorder.calls - found[0] - len(full.positions)

    # Smoothing gets at most half of what is left, here less than it needs. It is
    # cut short, which gives another motion, and the final check has the rest.
    timeout = found[0] + smoothing * 5 // 3
    plan, recorder = run(*arm[:2], timeout, arm[2], seed=4, **ARM)
    assert not np.array_equal(plan.positions, full.positions)
    assert_every_sample_accepted(plan, recorder)

    # A straight line has nothing to smooth: one check less cuts the final check.
    line = {
        "joint_limits": [(-2.0, 2.0)],
        "velocity_limits": [1.0],
        "acceleration_limits": [2.0],
    }
    _, recorder = run([0.0], [1.0], 10**9, lambda q: True, **line)
    needed = recorder.calls
    run([0.0], [1.0], needed, lambda q: True, **line)
    with pytest.raises(PlanningError) as error:
        run([0.0], [1.0], needed - 1, lambda q: True, **line)
    assert error.value.reason == "timeout"


def test_slow_check_still_gives_a_motion_without_stops(monkeypatch):
    # 3 ms per check on a simulated clock, so that the result does not depend on
    # the machine. Shortening alone could use up all the time for smoothing.
    clock = [0.0]
    monkeypatch.setattr(motion_planner.time, "monotonic", lambda: clock[0])

    def check(q):
        clock[0] += 0.003
        return arm_is_valid(q)

    solved = 0
    for seed in range(10):
        clock[0] = 0.0
        try:
            plan = plan_motion(
                ARM_START, ARM_GOAL, check, seed=seed, timeout=5.0, **ARM
            )
        except PlanningError:
            continue
        solved += 1
        assert np.abs(plan.velocities[1:-1]).max(axis=1).min() > 1e-6
    assert solved >= 7


def test_final_check_sees_exactly_what_is_returned(monkeypatch):
    # Exaggerated rounding errors, so that clipping and the exact ends change bits.
    time_curve = motion_planner._time_curve

    def inexact(*args):
        for times, positions, velocities, accelerations, last in time_curve(*args):
            yield times, positions + 1e-12, velocities, accelerations, last

    monkeypatch.setattr(motion_planner, "_time_curve", inexact)
    recorder = Recorder(lambda q: True)
    plan = plan_line([0.0, 2.0], [1.0, 2.0], recorder)  # joint 2 is on its limit
    last_calls = np.array(recorder.accepted[-len(plan.positions) :])
    assert last_calls.tobytes() == plan.positions.tobytes()


def test_every_second_retry_searches_with_a_finer_step(monkeypatch):
    time_curve, search = motion_planner._time_curve, motion_planner._search
    timed, sampling, steps = [], [False], []

    def timing(*args):
        timed.append(True)
        sampling[0] = True
        return time_curve(*args)

    def searching(start, goal, checker, *args):
        steps.append(checker.max_joint_step)
        return search(start, goal, checker, *args)

    def is_valid(q):
        rejected = sampling[0] and len(timed) <= 10  # one sample of ten motions
        sampling[0] = False
        return not rejected

    monkeypatch.setattr(motion_planner, "_time_curve", timing)
    monkeypatch.setattr(motion_planner, "_search", searching)
    plan_line([-1.0, 0.0], [1.0, 0.0], is_valid)
    # The straight line first, then searches: four halvings and no more.
    assert steps == [STEP / n for n in (1, 2, 2, 4, 4, 8, 8, 16, 16, 16)]


def test_path_is_shortened_and_its_corners_are_rounded(monkeypatch):
    start, goal = np.array([-1.0, 0.0]), np.array([1.0, 0.0])
    roundabout = [start, np.array([-1.0, 1.5]), np.array([1.0, 1.5]), goal]
    monkeypatch.setattr(motion_planner, "_search", lambda *args: list(roundabout))
    plan = plan_line(start, goal, lambda q: np.abs(q).max() > 0.2)
    lengths = np.linalg.norm(np.diff(plan.waypoints, axis=0), axis=1)
    assert lengths.sum() < 3.5  # rad; 5 before shortening
    assert np.all(np.any(plan.velocities[1:-1] != 0, axis=1))  # no stop on the way


def test_repeated_waypoints_do_not_reach_the_plan(monkeypatch):
    start, corner, goal = np.zeros(2), np.array([1.0, 0.0]), np.ones(2)
    path = [start, start + 1e-12, corner, corner.copy(), goal]
    monkeypatch.setattr(motion_planner, "_shorten", lambda *args: list(path))
    plan = plan_line(start, goal, lambda q: True)
    np.testing.assert_array_equal(plan.waypoints, [start, corner, goal])


def test_tiny_step_times_out_without_listing_the_check_points():
    with pytest.raises(PlanningError) as error:
        plan_line(
            np.zeros(7), np.ones(7), lambda q: True, max_joint_step=1e-10, timeout=0.2
        )
    assert error.value.reason == "timeout"
    checker = motion_planner._Checker(lambda q: True, 1e-10, time.monotonic())
    with pytest.raises(motion_planner._DeadlinePassed):
        checker.piece(motion_planner._corner(np.zeros(2), *np.eye(2), 0.5))


def test_float32_timeout_keeps_precision_at_large_clock_values(monkeypatch):
    monkeypatch.setattr(motion_planner.time, "monotonic", lambda: 200_000.0)
    plan = plan_line([0.0], [0.0], lambda q: True, timeout=np.float32(0.005))
    np.testing.assert_array_equal(plan.times, [0.0])


@pytest.mark.parametrize("timeout", [0.0215, 0.025])
def test_tiny_period_times_out_without_allocating_whole_plan(monkeypatch, timeout):
    # 22 checks reach the end of the line. Time runs out either there or
    # during the first few samples. Guard both ways to build the sample grid.
    clock = [0.0]
    monkeypatch.setattr(motion_planner.time, "monotonic", lambda: clock[0])

    def check(q):
        clock[0] += 0.001
        return True

    linspace = np.linspace

    def bounded(begin, end, count, *args, **kwargs):
        assert count <= 100_000
        return linspace(begin, end, count, *args, **kwargs)

    monkeypatch.setattr(np, "linspace", bounded)
    arange = np.arange

    def bounded_range(start, stop=None, *args, **kwargs):
        assert (start if stop is None else stop - start) <= 100_000
        return arange(start, stop, *args, **kwargs)

    monkeypatch.setattr(np, "arange", bounded_range)
    with pytest.raises(PlanningError, match="timeout"):
        plan_line([0.0], [1.0], check, sample_period=1e-6, timeout=timeout)
    assert clock[0] == pytest.approx(np.ceil(timeout * 1000) / 1000)


def test_dense_samples_keep_velocity_across_batches():
    plan = plan_line([0.0], [1.0], lambda q: True, sample_period=0.00005)
    assert len(plan.times) > 30_000
    assert np.all(np.diff(plan.times) > 0)
    assert np.max(np.diff(plan.times)) <= 0.00005 * WITHIN
    assert np.all(plan.velocities[1:-1] > 0)
    assert plan.velocities[-1, 0] == 0


def test_exception_from_check_is_passed_on():
    class Cancelled(Exception):
        pass

    def cancel(q):
        raise Cancelled

    with pytest.raises(Cancelled):
        plan_line([0.0], [1.0], cancel)


def test_none_means_blocked():
    with pytest.raises(PlanningError) as error:
        plan_line([0.0], [1.0], lambda q: None)
    assert error.value.reason == "start_invalid"


def test_check_may_modify_its_argument():
    def scribble(q):
        assert q.dtype == np.float64 and q.shape == (2,)
        valid = arm_is_valid(q)
        q[:] = 99.0
        return valid

    expected = plan_motion(ARM_START, ARM_GOAL, arm_is_valid, seed=1, **ARM)
    plan = plan_motion(ARM_START, ARM_GOAL, scribble, seed=1, **ARM)
    np.testing.assert_array_equal(plan.positions, expected.positions)


def test_start_equals_goal():
    recorder = Recorder(lambda q: True)
    plan = plan_line([0.5, -0.5], [0.5, -0.5], recorder)
    assert isinstance(plan, MotionPlan) and recorder.calls == 1
    np.testing.assert_array_equal(plan.times, [0.0])
    np.testing.assert_array_equal(plan.positions, [[0.5, -0.5]])
    np.testing.assert_array_equal(plan.velocities, [[0.0, 0.0]])
    np.testing.assert_array_equal(plan.accelerations, [[0.0, 0.0]])


def test_one_joint():
    plan = plan_line([-1.0], [1.0], lambda q: True)
    assert_well_formed(plan, [-1.0], [1.0], 1.0, 2.0)
    assert plan.times[-1] == pytest.approx(2.5, rel=0.01)
    with pytest.raises(PlanningError) as error:
        plan_line([-1.0], [1.0], lambda q: abs(q[0]) > 0.3, timeout=0.2)
    assert error.value.reason == "timeout"


def test_start_on_a_joint_limit():
    plan = plan_line([-2.0, 2.0], [2.0, -2.0], lambda q: np.linalg.norm(q) > 0.5)
    assert_well_formed(plan, [-2.0, 2.0], [2.0, -2.0], 1.0, 2.0)
    assert np.all(np.abs(plan.positions) <= 2.0)


def test_start_and_goal_a_hair_apart():
    plan = plan_line([0.0, 0.0], [1e-13, 0.0], lambda q: True)
    assert_well_formed(plan, [0.0, 0.0], [1e-13, 0.0], 1.0, 2.0)


GOOD = {
    "start": [0.0, 0.0],
    "goal": [1.0, 1.0],
    "joint_limits": [(-2.0, 2.0)] * 2,
    "velocity_limits": [1.0, 1.0],
    "acceleration_limits": [1.0, 1.0],
}


@pytest.mark.parametrize(
    "bad",
    [
        {"start": [[0.0, 0.0]]},
        {"start": []},
        {"goal": [1.0]},
        {"goal": [1.0, np.nan]},
        {"start": [-3.0, 0.0]},
        {"goal": [1.0, 3.0]},
        {"joint_limits": [(-2.0, 2.0)]},
        {"joint_limits": [(-np.inf, np.inf)] * 2},
        {"joint_limits": [(2.0, -2.0)] * 2},
        {"joint_limits": [(-1.7e308, 1.7e308)] * 2},
        {"velocity_limits": [1.0]},
        {"velocity_limits": [1.0, 0.0]},
        {"acceleration_limits": [1.0, -1.0]},
        {"acceleration_limits": [1.0, np.inf]},
        {"max_joint_step": 0.0},
        {"timeout": -1.0},
        {"timeout": np.nan},
        {"sample_period": 0.0},
        {"max_joint_step": np.array([0.1, 0.1])},
        {"timeout": np.array([1.0, 1.0])},
        {"sample_period": np.array([0.01, 0.01])},
        {"seed": -1},
        {"goal": []},
        {"goal": np.zeros((0, 2))},
        {"goal": [[1.0]]},
        {"goal": np.ones((1, 1, 2))},
        {"goal": [[1.0, 1.0], [1.0]]},
        {"goal": [[1.0, 1.0], [1.0, np.nan]]},
        {"goal": [[1.0, 1.0], [1.0, 3.0]]},
        {"attempts": 0},
        {"attempts": -1},
        {"attempts": 1.5},
        {"attempts": 2.0},
        {"attempts": True},
        {"attempts": None},
    ],
    ids=str,
)
def test_bad_arguments(bad):
    recorder = Recorder(lambda q: True)
    arguments = {**GOOD, **bad}
    start, goal = arguments.pop("start"), arguments.pop("goal")
    with pytest.raises(ValueError):
        plan_motion(start, goal, recorder, **arguments)
    assert recorder.calls == 0


# ---------------------------------------------------------------------------
# Numbers at the edge of float64
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad",
    [
        {"max_joint_step": 1e-310},
        {"max_joint_step": 5e-324},  # halving it gives 0
        {"max_joint_step": 1e-307},  # countable, but not after the halvings
        {"velocity_limits": np.array([1e-200])},
        {"acceleration_limits": np.array([1e-200])},
        {"acceleration_limits": np.array([1e-320])},
        {"sample_period": 1e-310},  # the number of samples overflows
        {"sample_period": 5e-324},
    ],
)
def test_numbers_that_cannot_be_computed_with_are_rejected(bad):
    recorder = Recorder(lambda q: True)
    arguments = {
        "joint_limits": [(-2.0, 2.0)],
        "velocity_limits": np.array([1.0]),
        "acceleration_limits": np.array([2.0]),
        "seed": 0,
        **bad,
    }
    with pytest.raises(ValueError, match=next(iter(bad))):
        plan_motion(np.zeros(1), np.ones(1), recorder, **arguments)
    assert recorder.calls == 0


def test_tiny_but_countable_step_ends_at_the_timeout():
    begin = time.monotonic()
    with pytest.raises(PlanningError) as error:
        plan_line([0.0], [1.0], lambda q: True, max_joint_step=1e-300, timeout=0.2)
    assert error.value.reason == "timeout"
    assert time.monotonic() - begin < 5


def test_tiny_but_countable_period_ends_at_the_timeout():
    with pytest.raises(PlanningError) as error:
        plan_line([0.0], [1.0], lambda q: True, sample_period=1e-9, timeout=0.2)
    assert error.value.reason == "timeout"


@pytest.mark.parametrize("name", ["velocity_limits", "acceleration_limits"])
def test_small_limits_still_work(name):
    plan = plan_line([0.0], [1e-3], lambda q: True, **{name: np.array([1e-3])})
    assert plan.positions[-1] == 1e-3


@pytest.mark.parametrize("small", [1e-10, 1e-11, 1e-13])
@pytest.mark.parametrize("sign", [1, -1])
def test_acceleration_limit_of_a_hardly_moving_joint_holds(small, sign):
    waypoints = [[-1, -sign * small], [0, 0], [1, 0]]
    limits = np.array([1.0, 1e-3 * small])
    with np.errstate(divide="raise", invalid="raise"):
        times, _, velocities, accelerations = time_waypoints(
            waypoints, np.array([0.0, 0.5, 0.0]), [10.0, 10.0], limits
        )
    assert np.all(np.isfinite(times)) and np.all(np.isfinite(velocities))
    assert (np.abs(accelerations) / limits).max() <= WITHIN


# ---------------------------------------------------------------------------
# Several goals
# ---------------------------------------------------------------------------


def assert_same_plan(first, second):
    for name in ("waypoints", "times", "positions", "velocities", "accelerations"):
        np.testing.assert_array_equal(getattr(first, name), getattr(second, name))


def assert_ends_at_one_of(plan, goals):
    assert plan.positions[-1].tobytes() in {np.array(g).tobytes() for g in goals}


def test_motion_ends_exactly_at_one_of_the_goals():
    goals = np.array([[1.0, 0.1], [1.2, -0.7], [0.9, 0.3]])
    assert all(arm_is_valid(q) for q in goals)
    for seed in range(10):
        recorder = Recorder(arm_is_valid)
        plan = plan_motion(ARM_START, goals, recorder, seed=seed, **ARM)
        assert_ends_at_one_of(plan, goals)
        assert_well_formed(
            plan,
            ARM_START,
            plan.positions[-1],
            ARM["velocity_limits"],
            ARM["acceleration_limits"],
        )
        assert_every_sample_accepted(plan, recorder)
        assert min(clearance(q) for q in densify(plan.positions, STEP / 10)) > 0


@pytest.mark.parametrize("order", [[0, 1], [1, 0]])
def test_fastest_free_straight_line_is_taken(order):
    goals = np.array([[0.5, 0.0], [-1.5, 0.0]])[order]
    plan = plan_line([0.0, 0.0], goals, lambda q: True)
    np.testing.assert_array_equal(plan.positions[-1], [0.5, 0.0])
    assert_same_plan(plan, plan_line([0.0, 0.0], [0.5, 0.0], lambda q: True))


def test_blocked_goal_is_dropped():
    blocked = np.zeros(2)  # the arm is stretched out into the obstacle
    assert not arm_is_valid(blocked)
    plan = plan_motion(ARM_START, [blocked, [-1.0, 1.0]], arm_is_valid, seed=0, **ARM)
    np.testing.assert_array_equal(plan.positions[-1], [-1.0, 1.0])


def test_blocked_goal_is_not_a_root_of_the_search(monkeypatch):
    search, roots = motion_planner._search, []

    def spy(start, goals, *args):
        roots.append(goals.copy())
        return search(start, goals, *args)

    monkeypatch.setattr(motion_planner, "_search", spy)
    plan_motion(ARM_START, [np.zeros(2), ARM_GOAL], arm_is_valid, seed=0, **ARM)
    np.testing.assert_array_equal(roots, [[ARM_GOAL]])


def no_search(*args):
    raise AssertionError("a straight line to a goal was free")


def test_next_straight_line_is_tried_before_a_search(monkeypatch):
    monkeypatch.setattr(motion_planner, "_search", no_search)
    goals = [[0.5, 0.0], [-1.5, 0.0]]
    plan = plan_line([0.0, 0.0], goals, lambda q: abs(q[0] - 0.25) > 0.05)
    np.testing.assert_array_equal(plan.positions[-1], [-1.5, 0.0])


def test_next_straight_line_is_tried_after_a_rejected_motion(monkeypatch):
    time_curve = motion_planner._time_curve
    timed, sampling = [], [False]

    def timing(*args):
        timed.append(True)
        sampling[0] = True
        return time_curve(*args)

    def is_valid(q):
        rejected = sampling[0] and len(timed) == 1  # one sample of one motion
        sampling[0] = False
        return not rejected

    monkeypatch.setattr(motion_planner, "_time_curve", timing)
    monkeypatch.setattr(motion_planner, "_search", no_search)
    plan = plan_line([0.0, 0.0], [[0.5, 0.0], [-1.5, 0.0]], is_valid)
    np.testing.assert_array_equal(plan.positions[-1], [-1.5, 0.0])


def test_straight_lines_are_ordered_by_their_time_in_step():
    # Alone, the joints reach [1, 1] sooner (1.01 s against 1.16 s), but in step
    # the straight line takes 1.25 s against 1.16 s.
    plan = plan_line(
        [0.0, 0.0],
        [[1.0, 1.0], [1.15, 0.0]],
        lambda q: True,
        velocity_limits=np.array([1.0, 10.0]),
        acceleration_limits=np.array([100.0, 4.0]),
    )
    np.testing.assert_array_equal(plan.positions[-1], [1.15, 0.0])


def test_duration_of_a_move_that_never_reaches_full_speed():
    durations = motion_planner._straight_durations(
        np.zeros(1), np.ones((1, 1)), np.array([10.0]), np.array([1.0])
    )
    np.testing.assert_array_equal(durations, [[2.0], [2.0]])


def test_search_that_stops_short_still_ends_exactly_at_the_goal(monkeypatch):
    start, goal = np.array([-1.0, 0.0]), np.array([1.0, 0.0])
    path = [start, np.array([0.0, 1.5]), goal + 1e-12]
    monkeypatch.setattr(motion_planner, "_search", lambda *args: list(path))
    plan = plan_line(start, goal, lambda q: np.abs(q).max() > 0.2)
    assert plan.positions[-1].tobytes() == goal.tobytes()


def test_many_goals_that_need_a_search():
    goals = np.tile(ARM_GOAL, (70, 1))  # more than a tree holds at first
    plan = plan_motion(ARM_START, goals, arm_is_valid, seed=0, **ARM)
    np.testing.assert_array_equal(plan.positions[-1], ARM_GOAL)


def test_all_goals_blocked():
    goals = [[0.0, 0.0], [0.1, 0.0]]
    assert not any(arm_is_valid(q) for q in goals)
    with pytest.raises(PlanningError) as error:
        plan_motion(ARM_START, goals, arm_is_valid, **ARM)
    assert error.value.reason == "goal_invalid"


def test_goal_that_needs_search_while_another_is_sealed_off():
    sealed = np.array([-1.0, 1.2])  # the nearer goal, inside a closed ring

    def is_valid(q):
        return arm_is_valid(q) and not 0.2 < np.linalg.norm(q - sealed) < 0.5

    assert is_valid(sealed) and is_valid(ARM_GOAL)
    for seed in range(10):
        plan = plan_motion(ARM_START, [sealed, ARM_GOAL], is_valid, seed=seed, **ARM)
        np.testing.assert_array_equal(plan.positions[-1], ARM_GOAL)
        assert len(plan.waypoints) >= 3
        assert min(clearance(q) for q in densify(plan.positions, STEP / 10)) > 0


def test_start_among_the_goals_rests():
    recorder = Recorder(lambda q: True)
    plan = plan_line([0.5, -0.5], [[1.0, 1.0], [0.5, -0.5]], recorder)
    assert recorder.calls == 1
    np.testing.assert_array_equal(plan.positions, [[0.5, -0.5]])


def test_one_row_of_goals_equals_a_single_goal():
    def run(goal):
        recorder = Recorder(arm_is_valid)
        plan = plan_motion(ARM_START, goal, recorder, seed=3, **ARM)
        return plan, np.array(recorder.accepted)

    single, asked = run(ARM_GOAL)
    row, asked_for_row = run(ARM_GOAL[None])
    assert_same_plan(single, row)
    np.testing.assert_array_equal(asked, asked_for_row)


def test_one_joint_with_several_goals():
    # The nearer goal lies behind a wall that a single joint cannot go round.
    plan = plan_line([0.0], [[-0.5], [1.5]], lambda q: abs(q[0] + 0.25) > 0.05)
    assert_well_formed(plan, [0.0], [1.5], 1.0, 2.0)


# Waypoints 1, 9 and 17 of 19, rad.
REFERENCE_CORNERS = [
    [-1.00979123, 0.00699994],
    [-0.39100352, 0.47161589],
    [0.93920375, 0.00734558],
]


def test_single_goal_reproduces_the_first_version():
    # Recorded from the planner before it took several goals (commit adab734).
    def is_valid(q):
        return not (abs(q[0]) < 0.2 and q[1] < 0.5)

    recorder = Recorder(is_valid)
    plan = plan_line([-1.0, 0.0], [1.0, 0.0], recorder, seed=3)
    assert recorder.calls == 3690
    assert len(plan.waypoints) == 19
    np.testing.assert_allclose(plan.waypoints[[1, 9, 17]], REFERENCE_CORNERS, atol=1e-8)
    assert plan.times[-1] == pytest.approx(3.045144918, abs=1e-8)


# ---------------------------------------------------------------------------
# Several attempts
# ---------------------------------------------------------------------------


def test_attempts_returns_the_shortest_confirmed_motion(monkeypatch):
    time_curve = motion_planner._time_curve
    timed = []

    def spy(*args):
        batches = list(time_curve(*args))
        times, positions = zip(*(batch[:2] for batch in batches))
        timed.append((np.concatenate(times), np.concatenate(positions)))
        return iter(batches)

    monkeypatch.setattr(motion_planner, "_time_curve", spy)
    improved = 0
    for seed in range(5):
        timed.clear()
        plan = plan_motion(
            ARM_START,
            ARM_GOAL,
            arm_is_valid,
            seed=seed,
            attempts=4,
            timeout=60.0,
            **ARM,
        )
        confirmed = [
            times[-1]
            for times, positions in timed
            if all(arm_is_valid(q) for q in positions)
        ]
        assert len(confirmed) == 4
        assert plan.times[-1] == min(confirmed)
        improved += plan.times[-1] < confirmed[0]
    assert improved >= 2


def test_attempts_never_gives_a_longer_motion():
    goals = [ARM_GOAL, [1.2, -0.7]]
    for seed in range(10):
        first, best = (
            plan_motion(
                ARM_START,
                goals,
                arm_is_valid,
                seed=seed,
                attempts=attempts,
                timeout=60.0,
                **ARM,
            )
            for attempts in (1, 3)
        )
        assert best.times[-1] <= first.times[-1]
        assert_ends_at_one_of(best, goals)


def test_deadline_after_a_confirmed_motion_returns_it(monkeypatch):
    # A clock that advances by one second per check makes the deadline exact.
    clock = [0]
    monkeypatch.setattr(motion_planner.time, "monotonic", lambda: clock[0])

    def run(timeout, attempts):
        clock[0] = 0

        def check(q):
            clock[0] += 1
            return arm_is_valid(q)

        recorder = Recorder(check)
        try:
            plan = plan_motion(
                ARM_START,
                ARM_GOAL,
                recorder,
                seed=4,
                timeout=timeout,
                attempts=attempts,
                **ARM,
            )
        except PlanningError as error:
            assert error.reason == "timeout"
            plan = None
        assert recorder.calls <= timeout  # no check after the deadline
        return plan, recorder

    _, unlimited = run(10**9, 1)
    solved = 0
    for timeout in np.linspace(1, 4 * unlimited.calls, 30).astype(int):
        first, _ = run(int(timeout), 1)
        best, recorder = run(int(timeout), 10**9)
        assert (best is None) == (first is None)
        if best is None:
            continue
        solved += 1
        assert recorder.calls == timeout  # it went on until the time was up
        assert best.times[-1] <= first.times[-1]
        assert_every_sample_accepted(best, recorder)
    assert solved >= 10


def test_attempts_do_not_stop_at_a_slow_straight_line_to_a_far_goal():
    def is_valid(q):  # blocks the straight line to the near goal
        return np.linalg.norm(q - [0.25, 0.0]) > 0.1

    for seed in range(3):
        plan = plan_line(
            [0.0, 0.0],
            [[0.5, 0.0], [-1.5, 0.0]],
            is_valid,
            attempts=5,
            seed=seed,
        )
        np.testing.assert_array_equal(plan.positions[-1], [0.5, 0.0])


def test_attempts_continue_when_timed_line_is_slower_than_its_bound():
    # On a coarse timing grid this line takes 0.397 s. Splitting it allows
    # the planner to approach the 0.2085 s rest-to-rest lower bound.
    plan = plan_line(
        [0.0],
        [0.0396993],
        lambda q: True,
        joint_limits=[(-0.04, 0.04)],
        velocity_limits=[0.2],
        acceleration_limits=[20.0],
        attempts=10,
    )
    assert plan.times[-1] < 0.22


def test_attempts_try_a_line_that_timing_may_make_faster():
    # A move this short is timed well above its ideal duration, here 0.397 s for
    # the nearer goal and 0.301 s for the other.
    plan = plan_line(
        [0.0],
        [[0.0396993], [-0.0401880]],
        lambda q: True,
        velocity_limits=[0.2],
        acceleration_limits=[20.0],
        attempts=2,
    )
    np.testing.assert_array_equal(plan.positions[-1], [-0.0401880])


def test_a_line_that_cannot_be_faster_uses_no_attempt(monkeypatch):
    search, searches = motion_planner._search, []

    def spy(*args):
        searches.append(True)
        return search(*args)

    monkeypatch.setattr(motion_planner, "_search", spy)
    plan_line(
        [0.0, 0.0],
        [[1.0, 1.0], [-1.0, -1.0]],
        lambda q: True,
        velocity_limits=np.array([1.0, 10.0]),
        acceleration_limits=np.array([100.0, 4.0]),
        attempts=2,
    )
    assert len(searches) == 1


@pytest.mark.parametrize("goal", [[1.0, 0.0], [[-1.5, 0.0], [1.0, 0.0]]])
@pytest.mark.parametrize("acceleration", [1.0, 3.0])
def test_no_further_attempt_when_none_can_be_faster(goal, acceleration):
    once, often = Recorder(lambda q: True), Recorder(lambda q: True)
    # With 3 rad/s^2 the timing grid makes the motion 0.003 % slower than its bound.
    limits = {"acceleration_limits": [acceleration, acceleration]}
    first = plan_line([0.0, 0.0], goal, once, **limits)
    best = plan_line([0.0, 0.0], goal, often, attempts=100, **limits)
    assert often.calls == once.calls
    assert_same_plan(first, best)


def test_no_search_when_second_line_reaches_bound_after_blocked_first(monkeypatch):
    # Both goals have the same lower bound. Only the second line is free.
    def no_search(*_):
        raise AssertionError("searched although no goal can be reached faster")

    monkeypatch.setattr(motion_planner, "_search", no_search)
    plan = plan_motion(
        [0.0],
        [[-1.0], [1.0]],
        lambda q: not -0.6 < q[0] < -0.4,
        joint_limits=[(-2.0, 2.0)],
        velocity_limits=[1.0],
        acceleration_limits=[1.0],
        attempts=5,
        seed=0,
    )
    assert plan.times[-1] == pytest.approx(2.0)
    assert plan.positions[-1] == 1.0


def test_attempts_go_on_when_joints_in_step_are_not_fastest():
    # Joint 1 is limited by its speed and joint 2 by its acceleration. Alone they
    # need 1.01 s and 1 s; moving in step along the straight line needs 1.25 s.
    limits = {
        "velocity_limits": np.array([1.0, 10.0]),
        "acceleration_limits": np.array([100.0, 4.0]),
    }
    once, often = Recorder(lambda q: True), Recorder(lambda q: True)
    first = plan_line([0.0, 0.0], [1.0, 1.0], once, **limits)
    best = plan_line([0.0, 0.0], [1.0, 1.0], often, attempts=3, **limits)
    assert often.calls > once.calls
    assert best.times[-1] <= first.times[-1]


def test_attempts_accepts_a_numpy_integer():
    plan_line([0.0], [1.0], lambda q: True, attempts=np.int64(2))


def test_same_seed_gives_the_same_plan():
    first, second = (
        plan_motion(ARM_START, ARM_GOAL, arm_is_valid, seed=7, **ARM) for _ in range(2)
    )
    for name in ("waypoints", "times", "positions", "velocities", "accelerations"):
        np.testing.assert_array_equal(getattr(first, name), getattr(second, name))


def test_import_stays_light():
    code = (
        "import sys, ManipulaPy.motion_planner\n"
        "print([m for m in ('numba', 'matplotlib', 'torch') if m in sys.modules])"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert result.stdout.strip().splitlines()[-1] == "[]"


def test_module_is_reachable_from_the_package():
    import ManipulaPy

    assert ManipulaPy.motion_planner is motion_planner
    assert "motion_planner" in dir(ManipulaPy)
