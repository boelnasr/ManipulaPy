#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""The self-collision check of many configurations against the single check.

Copyright (c) 2025 Mohamed Aboelnasr
Licensed under the GNU Affero General Public License v3.0 or later (AGPL-3.0-or-later)
"""

import logging
import warnings
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest

from ManipulaPy import collision
from ManipulaPy.collision import Box, CollisionModel
from ManipulaPy.ManipulaPy_data import get_robot_urdf, list_robots
from ManipulaPy.path_planning import OptimizedTrajectoryPlanning
from ManipulaPy.planning.collision_host import _all_free
from ManipulaPy.potential_field.collision import CollisionChecker

# A base offset and one joint of every supported kind: a prismatic carriage, a
# continuous arm, a mimic follower and a fixed tool. The tool can reach the post
# on the base.
_MIXED = """<robot name="mixed">
  <link name="world"/>
  <joint name="mount" type="fixed">
    <parent link="world"/><child link="base"/>
    <origin xyz="0.3 -0.2 0.5" rpy="0.4 -0.3 0.9"/>
  </joint>
  <link name="base"><collision><origin xyz="0 0 0.3"/>
    <geometry><box size="0.1 0.1 0.6"/></geometry></collision></link>
  <joint name="slide" type="prismatic">
    <parent link="base"/><child link="carriage"/><axis xyz="1 0 0"/>
    <origin xyz="0 0 0.1"/><limit lower="-0.3" upper="0.3" effort="1" velocity="1"/>
  </joint>
  <link name="carriage"><collision>
    <geometry><sphere radius="0.06"/></geometry></collision></link>
  <joint name="turn" type="continuous">
    <parent link="carriage"/><child link="arm"/><axis xyz="0 1 0"/>
    <origin xyz="0 0.12 0.2"/>
  </joint>
  <link name="arm"><collision><origin xyz="0 0 0.2"/>
    <geometry><cylinder radius="0.04" length="0.4"/></geometry></collision></link>
  <joint name="follow" type="revolute">
    <parent link="arm"/><child link="hand"/><axis xyz="1 0 0"/>
    <origin xyz="0 0 0.4"/><mimic joint="turn" multiplier="-1.5" offset="0.2"/>
    <limit lower="-9" upper="9" effort="1" velocity="1"/>
  </joint>
  <link name="hand"><collision><origin xyz="0 -0.1 0.1"/>
    <geometry><box size="0.08 0.3 0.08"/></geometry></collision></link>
  <joint name="tool" type="fixed">
    <parent link="hand"/><child link="tip"/><origin xyz="0 -0.2 0.2"/>
  </joint>
  <link name="tip"><collision>
    <geometry><sphere radius="0.07"/></geometry></collision></link>
</robot>
"""

_BLOCK = 256  # collision._BLOCK, spelled out so that the test fails first


@pytest.fixture(scope="module")
def mixed_urdf(tmp_path_factory) -> Path:
    path = tmp_path_factory.mktemp("mixed") / "mixed.urdf"
    path.write_text(_MIXED)
    return path


@pytest.fixture(scope="module")
def checkers():
    """CollisionChecker of a bundled robot, built once for the module."""
    built = {}

    def get(name: str) -> CollisionChecker:
        if name not in built:
            logger = logging.getLogger("ManipulaPy")
            level = logger.level
            logger.setLevel(logging.ERROR)
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    built[name] = CollisionChecker(get_robot_urdf(name))
            finally:
                logger.setLevel(level)
        return built[name]

    return get


def _random(robot, count: int, seed: int = 0) -> np.ndarray:
    limits = np.array(robot.joint_limits, dtype=float).reshape(-1, 2)
    limits[~np.isfinite(limits).all(axis=1)] = (-np.pi, np.pi)
    rng = np.random.default_rng(seed)
    return rng.uniform(*limits.T, size=(count, len(limits)))


def _loop(check, configurations) -> np.ndarray:
    return np.array([check(q) for q in configurations], dtype=bool)


def _arm_checker(name: str, checkers) -> CollisionChecker:
    """A fresh checker that holds the gripper, as the planner of the arm does."""
    full = checkers(name).robot
    tip = full._default_end_effector(warn=False).name
    checker = CollisionChecker.__new__(CollisionChecker)
    checker.__dict__.update(checkers(name).__dict__)
    assert checker._hold_grippers(full.extract_screw_axes(tip)["S_list"])
    return checker


@pytest.mark.parametrize("name", list_robots())
def test_bundled_robot_batch_equals_single(name, checkers) -> None:
    checker = checkers(name)
    q = _random(checker.robot, 60)

    batch = checker._colliding(q)
    after = checker.robot.cfg.copy()

    assert batch.dtype == bool and batch.shape == (len(q),)
    np.testing.assert_array_equal(batch, _loop(checker.check_collision, q))
    np.testing.assert_array_equal(after, checker.robot.cfg)


@pytest.mark.parametrize("name", ["panda"])
def test_held_gripper_batch_equals_single(name, checkers) -> None:
    checker = _arm_checker(name, checkers)
    size = len(checker._held[2])
    q = np.random.default_rng(1).uniform(-2.8, 2.8, size=(150, size))
    before = checker.robot.cfg.copy()

    batch = checker._colliding(q.astype(np.float32))

    np.testing.assert_array_equal(checker.robot.cfg, before)
    np.testing.assert_array_equal(
        batch, _loop(checker.check_collision, q.astype(np.float32))
    )
    assert batch.any() and not batch.all()


def test_held_gripper_checks_every_state(mixed_urdf) -> None:
    """A pose that only the second gripper state blocks is blocked."""
    checker = CollisionChecker(str(mixed_urdf))
    model = checker._model
    slide = np.linspace(-0.3, 0.3, 200)[:, None]
    states = np.array([[0.0, 0.0], [0.0, 0.0]])
    turns = np.linspace(-3.0, 3.0, 61)
    free = ~model._blocked(np.c_[slide, np.zeros_like(slide)])
    for turn in turns:
        second = model._blocked(np.c_[slide, np.full_like(slide, turn)])
        if (second & free).any():
            states[1, 1] = turn
            break
    checker._held = (model, states, [0])

    batch = checker._colliding(slide)

    assert (second & free).any()
    np.testing.assert_array_equal(batch, _loop(checker.check_collision, slide))
    assert batch[second & free].all()


@pytest.mark.parametrize("count", [0, 1, _BLOCK - 1, _BLOCK, _BLOCK + 1])
def test_block_boundaries(count, mixed_urdf) -> None:
    assert collision._BLOCK == _BLOCK
    checker = CollisionChecker(str(mixed_urdf))
    q = _random(checker.robot, count, seed=3)

    batch = checker._colliding(q)

    assert batch.shape == (count,)
    np.testing.assert_array_equal(batch, _loop(checker.check_collision, q))
    if count > 1:
        assert batch.any() and not batch.all()


@pytest.mark.parametrize("count", [_BLOCK - 1, _BLOCK, _BLOCK + 1])
def test_block_boundaries_with_held_gripper(count, checkers) -> None:
    checker = _arm_checker("panda", checkers)
    q = np.random.default_rng(4).uniform(-2.8, 2.8, size=(count, 7))

    np.testing.assert_array_equal(
        checker._colliding(q), _loop(checker.check_collision, q)
    )


def test_model_with_obstacle_and_margin(mixed_urdf) -> None:
    pose = np.eye(4)
    pose[:3, 3] = (0.5, -0.2, 1.0)
    model = CollisionModel(
        mixed_urdf,
        ["slide", "turn"],
        obstacles=[Box((0.2, 0.2, 0.2), pose, "crate")],
        margin=0.02,
    )
    q = np.random.default_rng(5).uniform((-0.3, -3.0), (0.3, 3.0), size=(400, 2))

    blocked = model._blocked(q)

    np.testing.assert_array_equal(blocked, ~_loop(model.is_valid, q))
    assert blocked.any() and not blocked.all()


def test_nan_distance_is_blocked(mixed_urdf) -> None:
    """A finite value so large that the centres overflow stays blocked."""
    model = CollisionModel(mixed_urdf, ["slide", "turn"])
    q = np.array([[0.0, 0.0], [1e308, 1.0], [0.0, 0.0]])

    with np.errstate(all="ignore"):
        np.testing.assert_array_equal(model._blocked(q), ~_loop(model.is_valid, q))


@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_model_rejects_what_is_valid_rejects(bad, mixed_urdf) -> None:
    model = CollisionModel(mixed_urdf, ["slide", "turn"])
    q = np.zeros((5, 2))
    q[2, 1] = bad
    with pytest.raises(ValueError) as single:
        model.is_valid(q[2])

    with pytest.raises(ValueError) as batch:
        model._blocked(q)
    assert str(batch.value) == str(single.value)
    with pytest.raises(ValueError):
        model._blocked(np.zeros((3, 3)))
    with pytest.raises(ValueError):
        model._blocked(np.zeros(2))


def test_checker_raises_at_the_same_sample_as_the_loop(mixed_urdf) -> None:
    checker = CollisionChecker(str(mixed_urdf))
    q = _random(checker.robot, 6)
    q[3, 0] = np.nan

    with pytest.raises(ValueError):
        checker._colliding(q)
    np.testing.assert_array_equal(checker.robot.cfg, q[3])


@pytest.mark.parametrize("dtype", [object, str])
def test_values_that_the_single_check_converts(dtype, mixed_urdf) -> None:
    checker = CollisionChecker(str(mixed_urdf))
    q = np.round(_random(checker.robot, 40), 3)
    want = _loop(checker.check_collision, q)
    np.testing.assert_array_equal(checker._colliding(q.astype(dtype)), want)


def test_checker_without_a_model_asks_check_collision() -> None:
    checker = CollisionChecker.__new__(CollisionChecker)
    checker._model = None
    checker.check_collision = Mock(side_effect=[False, True, False])

    np.testing.assert_array_equal(
        checker._colliding(np.zeros((3, 2))), [False, True, False]
    )


# --- the planner ---------------------------------------------------------------


def _planner(checker, joints: int) -> OptimizedTrajectoryPlanning:
    planner = OptimizedTrajectoryPlanning.__new__(OptimizedTrajectoryPlanning)
    planner.collision_checker = checker
    planner.joint_limits = np.array([[-3.0, 3.0]] * joints)
    return planner


def _blocked_path(checker) -> np.ndarray:
    """(40, n) float32 path with free ends and a collision in between."""
    q = _random(checker.robot, 400, seed=6).clip(-3.0, 3.0)
    free = q[~checker._colliding(q)]
    for start in free:
        for goal in free:
            path = np.linspace(start, goal, 40, dtype=np.float32)
            if checker._colliding(path).any():
                return path
    raise AssertionError("no blocked path found")


def _avoid(planner, path):
    rates = np.zeros_like(path)
    return planner._apply_collision_avoidance_cpu(path, rates, rates, 2.0)


def test_planner_result_is_that_of_the_single_check(mixed_urdf, monkeypatch) -> None:
    checker = CollisionChecker(str(mixed_urdf))
    path = _blocked_path(checker)
    batches = []
    original = CollisionChecker._colliding

    def record(self, configurations):
        batches.append(len(configurations))
        return original(self, configurations)

    monkeypatch.setattr(CollisionChecker, "_colliding", record)
    together = _avoid(_planner(checker, 2), path)
    assert batches and batches[0] == len(path)

    one_by_one = CollisionChecker(str(mixed_urdf))
    one_by_one.check_collision = Mock(side_effect=one_by_one.check_collision)
    alone = _avoid(_planner(one_by_one, 2), path)

    for a, b in zip(together, alone):
        np.testing.assert_array_equal(a, b)
    assert not np.array_equal(together[0], path), "a detour was expected"
    assert batches[-1] == len(path), "the detour's samples are checked together"


class _Asked:
    """Records the samples and reports the third one."""

    def __init__(self) -> None:
        self.samples = []

    def __call__(self, q, *_) -> bool:
        self.samples.append(np.array(q))
        return len(self.samples) == 3


def _own_object(asked, monkeypatch):
    class Own:
        def check_collision(self, q):
            return asked(q)

    return Own()


def _mock(asked, monkeypatch):
    return Mock(check_collision=Mock(side_effect=asked))


def _spec_mock(asked, monkeypatch):
    checker = Mock(spec=CollisionChecker)
    checker.check_collision.side_effect = asked
    return checker


def _subclass(asked, monkeypatch):
    class Sub(CollisionChecker):
        def check_collision(self, q):
            return asked(q)

    return Sub.__new__(Sub)


def _subclass_without_override(asked, monkeypatch):
    class Sub(CollisionChecker):
        pass

    checker = Sub.__new__(Sub)
    checker.check_collision = asked
    return checker


def _patched_instance(asked, monkeypatch):
    checker = CollisionChecker.__new__(CollisionChecker)
    checker.check_collision = asked
    return checker


def _patched_class(asked, monkeypatch):
    monkeypatch.setattr(CollisionChecker, "check_collision", lambda self, q: asked(q))
    return CollisionChecker.__new__(CollisionChecker)


@pytest.mark.parametrize(
    "build",
    [
        _own_object,
        _mock,
        _spec_mock,
        _subclass,
        _subclass_without_override,
        _patched_instance,
        _patched_class,
    ],
)
def test_other_checkers_are_asked_sample_by_sample(build, monkeypatch) -> None:
    asked = _Asked()
    monkeypatch.setattr(
        CollisionChecker,
        "_colliding",
        Mock(side_effect=AssertionError("checked together")),
        raising=False,
    )
    # Colliding at a goal, so that no detour is searched.
    path = np.linspace((0.0, 0.0), (1.0, 1.0), 3, dtype=np.float32)

    result = _avoid(_planner(build(asked, monkeypatch), 2), path)

    assert result[0] is path
    np.testing.assert_array_equal(asked.samples, path)


def test_a_detour_is_rejected_after_the_first_blocked_block(
    mixed_urdf, monkeypatch
) -> None:
    checker = CollisionChecker(str(mixed_urdf))
    q = _random(checker.robot, 200, seed=3)
    blocked = q[checker._colliding(q)][0]
    batches = []
    original = CollisionChecker._colliding

    def record(self, configurations):
        batches.append(len(configurations))
        return original(self, configurations)

    monkeypatch.setattr(CollisionChecker, "_colliding", record)

    assert not _all_free(checker, np.tile(blocked, (3 * _BLOCK, 1)))
    assert batches == [_BLOCK]


def test_a_checker_without_a_model_stops_at_the_first_collision(monkeypatch) -> None:
    checker = CollisionChecker.__new__(CollisionChecker)
    checker._model = None
    asked = []

    def check(self, q):
        asked.append(q)
        return True

    # As the class's own method: a checker that is otherwise plain.
    monkeypatch.setattr("ManipulaPy.potential_field.collision._CHECK_COLLISION", check)
    monkeypatch.setattr(CollisionChecker, "check_collision", check)

    assert not _all_free(checker, np.zeros((5, 2)))
    assert len(asked) == 1
