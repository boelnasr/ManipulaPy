#!/usr/bin/env python3

"""
Tests for the TRAC-IK solver module.

Copyright (c) 2025 Mohamed Aboelnasr
Licensed under the GNU Affero General Public License v3.0 or later (AGPL-3.0-or-later)
"""

import subprocess
import sys
import threading
import unittest
from collections import deque
from typing import Tuple
from unittest.mock import MagicMock, patch

import numpy as np

from ManipulaPy.kinematics import SerialManipulator
from ManipulaPy.kinematics.ik_helpers import _tip_jacobian
from ManipulaPy.trac_ik import TracIKSolver, trac_ik_solve


class _RobotFixtureMixin:
    """Shared 6-DOF robot fixture for trac_ik tests."""

    def _make_robot(self) -> SerialManipulator:
        """Build the shared 6-DOF SerialManipulator fixture."""
        Slist = np.array(
            [
                [0, 0, 1, 0, 0, 0],
                [0, -1, 0, -0.089, 0, 0],
                [0, -1, 0, -0.089, 0, 0.425],
                [0, -1, 0, -0.089, 0, 0.817],
                [1, 0, 0, 0, 0.109, 0],
                [0, -1, 0, -0.089, 0, 0.817],
            ]
        ).T
        M = np.array([[1, 0, 0, 0.817], [0, 1, 0, 0], [0, 0, 1, 0.191], [0, 0, 0, 1]])
        B_list = np.copy(Slist)
        joint_limits = [(-np.pi, np.pi)] * 6

        return SerialManipulator(
            M_list=M,
            omega_list=Slist[:3, :],
            S_list=Slist,
            B_list=B_list,
            joint_limits=joint_limits,
        )

    def _make_solver(self, robot=None) -> TracIKSolver:
        """Build a TracIKSolver wired to the fixture robot's FK/Jacobian."""
        if robot is None:
            robot = self._make_robot()
        return TracIKSolver(
            fk_func=lambda th: robot.forward_kinematics(th, frame="space"),
            jacobian_func=lambda th: robot.jacobian(th, frame="space"),
            joint_limits=robot.joint_limits,
            n_joints=len(robot.joint_limits),
        )

    def _reachable_target(self, robot=None) -> Tuple[np.ndarray, np.ndarray]:
        """Return a (T_desired, theta) pair known to be reachable."""
        if robot is None:
            robot = self._make_robot()
        theta_known = np.array([0.1, 0.2, -0.3, 0.4, -0.5, 0.6])
        return robot.forward_kinematics(theta_known, frame="space"), theta_known


# =====================================================================
# TracIKSolver construction
# =====================================================================
class TestTracIKSolverInit(unittest.TestCase, _RobotFixtureMixin):
    """Tests for TracIKSolver.__init__."""

    def test_init_stores_attributes(self) -> None:
        """Constructor should store n_joints, joint_limits, and bounds."""
        solver = self._make_solver()
        self.assertEqual(solver.n_joints, 6)
        self.assertEqual(len(solver.joint_limits), 6)
        self.assertEqual(len(solver.bounds), 6)

    def test_init_none_limits_use_defaults(self) -> None:
        """Joints with None limits should get ±2π bounds."""
        robot = self._make_robot()
        solver = TracIKSolver(
            fk_func=lambda th: robot.forward_kinematics(th, frame="space"),
            jacobian_func=lambda th: robot.jacobian(th, frame="space"),
            joint_limits=[(None, None), (-1.0, 1.0), (None, 2.0)],
            n_joints=3,
        )
        lb0, ub0 = solver.bounds[0]
        self.assertAlmostEqual(lb0, -2 * np.pi)
        self.assertAlmostEqual(ub0, 2 * np.pi)
        self.assertAlmostEqual(solver.bounds[1][0], -1.0)
        self.assertAlmostEqual(solver.bounds[2][0], -2 * np.pi)
        self.assertAlmostEqual(solver.bounds[2][1], 2.0)

    def test_custom_error_func(self) -> None:
        """Custom error_func should replace default."""
        robot = self._make_robot()
        custom_fn = MagicMock(return_value=(np.zeros(6), 0.0, 0.0))
        solver = TracIKSolver(
            fk_func=lambda th: robot.forward_kinematics(th, frame="space"),
            jacobian_func=lambda th: robot.jacobian(th, frame="space"),
            joint_limits=robot.joint_limits,
            n_joints=6,
            error_func=custom_fn,
        )
        self.assertIs(solver.error_func, custom_fn)


# =====================================================================
# solve() — parallel and sequential
# =====================================================================
class TestTracIKSolverSolve(unittest.TestCase, _RobotFixtureMixin):
    """Tests for TracIKSolver.solve (high-level API)."""

    def setUp(self) -> None:
        """Build robot, solver, and a reachable target for solve() tests."""
        self.robot = self._make_robot()
        self.solver = self._make_solver(self.robot)
        self.T_desired, self.theta_known = self._reachable_target(self.robot)

    def test_solve_parallel_success(self) -> None:
        """Parallel solve should find a solution for a reachable target."""
        theta, success, solve_time = self.solver.solve(
            self.T_desired, theta0=self.theta_known, timeout=2.0, use_parallel=True
        )
        self.assertTrue(success)
        self.assertEqual(theta.shape, (6,))
        self.assertGreater(solve_time, 0.0)

    def test_solve_sequential_success(self) -> None:
        """Sequential solve should also succeed."""
        theta, success, solve_time = self.solver.solve(
            self.T_desired,
            theta0=self.theta_known,
            timeout=2.0,
            use_parallel=False,
        )
        self.assertTrue(success)

    def test_solve_without_initial_guess(self) -> None:
        """Solve without theta0 should use workspace heuristic."""
        theta, success, solve_time = self.solver.solve(
            self.T_desired, theta0=None, timeout=2.0
        )
        # May or may not succeed without a good starting point, but should not crash
        self.assertEqual(theta.shape, (6,))
        self.assertGreater(solve_time, 0.0)

    def test_solve_returns_best_on_failure(self) -> None:
        """Unreachable target should return best attempt, success=False."""
        T_far = np.eye(4)
        T_far[:3, 3] = [100.0, 100.0, 100.0]  # Very far away
        theta, success, _ = self.solver.solve(T_far, timeout=0.1)
        self.assertFalse(success)
        self.assertEqual(theta.shape, (6,))

    def test_solve_respects_tolerances(self) -> None:
        """Tight tolerances should be honoured when success=True."""
        eomg, ev = 1e-4, 1e-4
        theta, success, _ = self.solver.solve(
            self.T_desired, theta0=self.theta_known, eomg=eomg, ev=ev, timeout=2.0
        )
        if success:
            T_result = self.robot.forward_kinematics(theta, frame="space")
            pos_err = np.linalg.norm(T_result[:3, 3] - self.T_desired[:3, 3])
            R_err = T_result[:3, :3].T @ self.T_desired[:3, :3]
            rot_err = np.arccos(np.clip((np.trace(R_err) - 1) / 2, -1, 1))
            self.assertLess(pos_err, ev)
            self.assertLess(rot_err, eomg)

    def test_solve_num_restarts(self) -> None:
        """Different num_restarts values should not crash."""
        for n in [1, 2, 5]:
            theta, _, _ = self.solver.solve(
                self.T_desired, theta0=self.theta_known, num_restarts=n, timeout=1.0
            )
            self.assertEqual(theta.shape, (6,))


# =====================================================================
# _generate_initial_guesses
# =====================================================================
class TestInitialGuesses(unittest.TestCase, _RobotFixtureMixin):
    """Tests for _generate_initial_guesses."""

    def setUp(self) -> None:
        """Build robot, solver, and a reachable target for guess tests."""
        self.robot = self._make_robot()
        self.solver = self._make_solver(self.robot)
        self.T_desired, _ = self._reachable_target(self.robot)

    def test_with_theta0(self) -> None:
        """First generated guess should be a copy of the provided theta0."""
        theta0 = np.ones(6) * 0.5
        guesses = self.solver._generate_initial_guesses(
            self.T_desired, theta0, num_restarts=5
        )
        # First guess should be copy of theta0
        np.testing.assert_array_almost_equal(guesses[0], theta0)
        self.assertGreaterEqual(len(guesses), 4)

    def test_without_theta0(self) -> None:
        """Without theta0, guesses should start with heuristic and midpoint."""
        guesses = self.solver._generate_initial_guesses(
            self.T_desired, None, num_restarts=6
        )
        self.assertGreaterEqual(len(guesses), 4)
        # First should be workspace heuristic, second midpoint
        self.assertEqual(guesses[0].shape, (6,))
        self.assertEqual(guesses[1].shape, (6,))

    def test_minimum_restarts(self) -> None:
        """With few restarts, should still generate core guesses."""
        guesses = self.solver._generate_initial_guesses(
            self.T_desired, None, num_restarts=1
        )
        # Always adds workspace heuristic + midpoint + zero + flipped
        self.assertGreaterEqual(len(guesses), 1)

    def test_guesses_differ_with_symmetric_limits(self) -> None:
        """Symmetric limits put midpoint, zero and flipped midpoint together."""
        guesses = self.solver._generate_initial_guesses(
            self.T_desired, None, num_restarts=5
        )
        self.assertEqual(len(guesses), 5)
        for i, guess in enumerate(guesses):
            for other in guesses[:i]:
                self.assertFalse(np.allclose(guess, other), f"guess {i} repeats")

    def test_repeated_guess_stays_with_infinite_limits(self) -> None:
        """No random configuration can be drawn from an infinite range."""
        solver = TracIKSolver(
            fk_func=lambda q: np.eye(4),
            jacobian_func=lambda q: np.zeros((6, 1)),
            joint_limits=[(-np.inf, np.inf)],
            n_joints=1,
        )
        theta, success, _ = solver.solve(np.eye(4), np.zeros(1), num_restarts=1)
        self.assertTrue(success)
        np.testing.assert_array_equal(theta, [0.0])


# =====================================================================
# SVD-robust Jacobian solve (tested via _dls_solver internals)
# =====================================================================
class TestSVDRobustSolve(unittest.TestCase, _RobotFixtureMixin):
    """Test SVD-robust solve behavior via _dls_solver."""

    def setUp(self) -> None:
        """Build robot, solver, and a reachable target for DLS robustness tests."""
        self.robot = self._make_robot()
        self.solver = self._make_solver(self.robot)
        self.T_desired, self.theta_known = self._reachable_target(self.robot)

    def test_well_conditioned(self) -> None:
        """DLS solver should converge from a good starting point."""
        stop_event = threading.Event()
        theta, success, error = self.solver._dls_solver(
            self.T_desired,
            self.theta_known,
            eomg=1e-3,
            ev=1e-3,
            timeout=5.0,
            stop_event=stop_event,
        )
        self.assertTrue(success)
        self.assertLess(error, 0.01)

    def test_near_singular(self) -> None:
        """DLS should handle configurations near singularities gracefully."""
        # Start from a nearly-singular configuration (extended arm)
        theta_singular = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        stop_event = threading.Event()
        theta, success, error = self.solver._dls_solver(
            self.T_desired,
            theta_singular,
            eomg=1e-2,
            ev=1e-2,
            timeout=2.0,
            stop_event=stop_event,
        )
        # Should return finite values regardless of success
        self.assertTrue(np.all(np.isfinite(theta)))

    def test_svd_failure_returns_zero(self) -> None:
        """If SVD raises LinAlgError, DLS should still return a result via fallback."""
        stop_event = threading.Event()
        # Patch SVD to fail, forcing fallback to normal equations
        with patch("numpy.linalg.svd", side_effect=np.linalg.LinAlgError):
            theta, success, error = self.solver._dls_solver(
                self.T_desired,
                self.theta_known,
                eomg=1e-3,
                ev=1e-3,
                timeout=0.5,
                stop_event=stop_event,
            )
        self.assertTrue(np.all(np.isfinite(theta)))

    def test_damping_effect(self) -> None:
        """DLS solver uses adaptive damping — verify it doesn't diverge."""
        stop_event = threading.Event()
        T_difficult = np.eye(4)
        T_difficult[:3, 3] = [0.5, 0.5, 0.5]
        theta, success, error = self.solver._dls_solver(
            T_difficult,
            np.zeros(6),
            eomg=1e-2,
            ev=1e-2,
            timeout=2.0,
            stop_event=stop_event,
        )
        self.assertTrue(np.all(np.isfinite(theta)))
        self.assertTrue(np.all(np.isfinite(error)))


# =====================================================================
# _detect_oscillation
# =====================================================================
class TestDetectOscillation(unittest.TestCase, _RobotFixtureMixin):
    """Tests for _detect_oscillation."""

    def setUp(self) -> None:
        """Build a solver for oscillation-detection tests."""
        self.solver = self._make_solver()

    def test_short_history_returns_false(self) -> None:
        """Too-short history should report neither stagnation nor oscillation."""
        history = deque([1.0, 2.0], maxlen=10)
        stag, osc = self.solver._detect_oscillation(history, window_size=5)
        self.assertFalse(stag)
        self.assertFalse(osc)

    def test_stagnation_detected(self) -> None:
        """Constant error should be detected as stagnation."""
        history = deque([0.5, 0.5, 0.5, 0.5, 0.5, 0.5], maxlen=10)
        stag, osc = self.solver._detect_oscillation(history, window_size=5)
        self.assertTrue(stag)

    def test_oscillation_detected(self) -> None:
        """Alternating error should be detected as oscillation."""
        history = deque([0.5, 0.6, 0.5, 0.6, 0.5, 0.6], maxlen=10)
        stag, osc = self.solver._detect_oscillation(history, window_size=5)
        self.assertTrue(osc)

    def test_decreasing_error_no_flags(self) -> None:
        """Steadily decreasing error should not flag anything."""
        history = deque([1.0, 0.8, 0.6, 0.4, 0.2, 0.1], maxlen=10)
        stag, osc = self.solver._detect_oscillation(history, window_size=5)
        self.assertFalse(stag)
        self.assertFalse(osc)

    def test_near_zero_stagnation(self) -> None:
        """Very small errors that are constant should stagnate."""
        history = deque([1e-12, 1e-12, 1e-12, 1e-12, 1e-12], maxlen=10)
        stag, _ = self.solver._detect_oscillation(history, window_size=5)
        self.assertTrue(stag)


# =====================================================================
# DLS solver perturbation recovery
# =====================================================================
class TestDLSPerturbationRecovery(unittest.TestCase, _RobotFixtureMixin):
    """Test DLS solver's perturbation recovery from stagnation."""

    def setUp(self) -> None:
        """Build robot and solver for perturbation-recovery tests."""
        self.robot = self._make_robot()
        self.solver = self._make_solver(self.robot)

    def test_perturbation_limit(self) -> None:
        """DLS with max_perturbations=0 should give up sooner."""
        T_far = np.eye(4)
        T_far[:3, 3] = [50.0, 50.0, 50.0]
        stop_event = threading.Event()
        theta, success, error = self.solver._dls_solver(
            T_far,
            np.zeros(6),
            eomg=1e-8,
            ev=1e-8,
            timeout=1.0,
            stop_event=stop_event,
            max_perturbations=0,
        )
        self.assertFalse(success)

    def test_perturbation_recovery_attempts(self) -> None:
        """DLS with higher max_perturbations should try harder."""
        stop_event = threading.Event()
        T_difficult = np.eye(4)
        T_difficult[:3, 3] = [0.3, 0.3, 0.3]
        theta, success, error = self.solver._dls_solver(
            T_difficult,
            np.zeros(6),
            eomg=1e-2,
            ev=1e-2,
            timeout=2.0,
            stop_event=stop_event,
            max_perturbations=5,
        )
        self.assertTrue(np.all(np.isfinite(theta)))


# =====================================================================
# _dls_solver
# =====================================================================
class TestDLSSolver(unittest.TestCase, _RobotFixtureMixin):
    """Tests for _dls_solver."""

    def setUp(self) -> None:
        """Build robot, solver, and a reachable target for _dls_solver tests."""
        self.robot = self._make_robot()
        self.solver = self._make_solver(self.robot)
        self.T_desired, self.theta_known = self._reachable_target(self.robot)

    def test_dls_converges(self) -> None:
        """DLS solver should converge to the reachable target with low error."""
        stop_event = threading.Event()
        theta, success, error = self.solver._dls_solver(
            self.T_desired,
            self.theta_known,
            eomg=1e-3,
            ev=1e-3,
            timeout=5.0,
            stop_event=stop_event,
        )
        self.assertTrue(success)
        self.assertLess(error, 0.01)

    def test_dls_respects_stop_event(self) -> None:
        """Should stop early when stop_event is set."""
        stop_event = threading.Event()
        stop_event.set()  # Already signalled
        theta, success, error = self.solver._dls_solver(
            self.T_desired,
            np.zeros(6),
            eomg=1e-6,
            ev=1e-6,
            timeout=10.0,
            stop_event=stop_event,
        )
        # Should exit immediately without converging
        self.assertFalse(success)

    def test_dls_respects_timeout(self) -> None:
        """Should return within reasonable time after timeout."""
        stop_event = threading.Event()
        T_far = np.eye(4)
        T_far[:3, 3] = [50.0, 50.0, 50.0]
        theta, success, error = self.solver._dls_solver(
            T_far,
            np.zeros(6),
            eomg=1e-8,
            ev=1e-8,
            timeout=0.05,
            stop_event=stop_event,
        )
        self.assertFalse(success)


# =====================================================================
# _sqp_solver
# =====================================================================
class TestSQPSolver(unittest.TestCase, _RobotFixtureMixin):
    """Tests for _sqp_solver."""

    def setUp(self) -> None:
        """Build robot, solver, and a reachable target for _sqp_solver tests."""
        self.robot = self._make_robot()
        self.solver = self._make_solver(self.robot)
        self.T_desired, self.theta_known = self._reachable_target(self.robot)

    def test_sqp_converges(self) -> None:
        """SQP solver should converge to the reachable target."""
        stop_event = threading.Event()
        theta, success, error = self.solver._sqp_solver(
            self.T_desired,
            self.theta_known,
            eomg=1e-3,
            ev=1e-3,
            timeout=5.0,
            stop_event=stop_event,
        )
        self.assertTrue(success)

    def test_sqp_respects_stop_event(self) -> None:
        """A pre-set stop_event should prevent SQP from converging."""
        stop_event = threading.Event()
        stop_event.set()
        theta, success, error = self.solver._sqp_solver(
            self.T_desired,
            np.zeros(6),
            eomg=1e-8,
            ev=1e-8,
            timeout=10.0,
            stop_event=stop_event,
        )
        # SQP objective returns 1e10 when stopped, so it won't converge
        self.assertFalse(success)

    def test_sqp_gradient_matches_finite_difference(self) -> None:
        """The gradient handed to SLSQP must point up the objective."""
        from scipy.optimize import approx_fprime, minimize

        robot = self.robot
        # The gradient needs the Jacobian of the end-effector point.
        solver = TracIKSolver(
            fk_func=self.solver.fk_func,
            jacobian_func=lambda th: _tip_jacobian(
                robot.jacobian(th, frame="space"),
                robot.forward_kinematics(th, frame="space")[:3, 3],
            ),
            joint_limits=robot.joint_limits,
            n_joints=6,
        )
        seen = {}

        def spy(fun, x0, **kwargs):
            seen["gradient"] = kwargs["jac"](x0)
            seen["numeric"] = approx_fprime(x0, fun, 1e-7)
            return minimize(fun, x0, **kwargs)

        with patch("scipy.optimize.minimize", spy):
            # A long timeout keeps the objective from returning its 1e10 stop value.
            solver._sqp_solver(
                self.T_desired, np.zeros(6), 1e-4, 1e-4, 600.0, threading.Event()
            )

        np.testing.assert_allclose(seen["gradient"], seen["numeric"], atol=1e-4)


# =====================================================================
# Time split between the DLS guesses and the SQP fallback
# =====================================================================
class TestTimeSplit(unittest.TestCase, _RobotFixtureMixin):
    """Failing DLS guesses must leave SQP its share of the timeout."""

    def test_sqp_runs_after_dls_used_its_whole_budget(self) -> None:
        """With a fake clock, SQP gets the 20% the DLS phase does not use."""
        solver = self._make_solver()
        T_desired, _ = self._reachable_target()
        clock = [0.0]
        dls_budgets, sqp_budgets = [], []

        def dls(T, guess, eomg, ev, timeout, stop_event, max_perturbations=3):
            dls_budgets.append(timeout)
            clock[0] += timeout + 1e-4  # a guess stops just after its budget
            return guess, False, 1.0

        def sqp(T, theta0, eomg, ev, timeout, stop_event):
            sqp_budgets.append(timeout)
            return theta0, False, 1.0

        with (
            patch("ManipulaPy.kinematics.trac_ik.time.perf_counter", lambda: clock[0]),
            patch.object(solver, "_dls_solver", dls),
            patch.object(solver, "_sqp_solver", sqp),
        ):
            solver.solve(T_desired, timeout=1.0)

        self.assertEqual(len(sqp_budgets), 1)
        self.assertGreater(sqp_budgets[0], 0.19)
        self.assertLessEqual(sum(dls_budgets), 0.8)

    def test_short_timeout_goes_to_dls(self) -> None:
        """A share too short for SQP must not be taken from DLS."""
        solver = self._make_solver()
        T_desired, _ = self._reachable_target()
        for timeout in (0.01, 0.04, 0.05, 0.06):
            clock = [0.0]

            def dls(T, guess, eomg, ev, budget, stop_event, max_perturbations=3):
                clock[0] += budget + 1e-4
                return guess, False, 1.0

            with (
                patch(
                    "ManipulaPy.kinematics.trac_ik.time.perf_counter",
                    lambda: clock[0],
                ),
                patch.object(solver, "_dls_solver", dls),
                patch.object(solver, "_sqp_solver") as sqp,
            ):
                solver.solve(T_desired, timeout=timeout)

            sqp.assert_not_called()
            self.assertGreater(clock[0], min(0.9 * timeout, timeout - 0.0051))

    def test_scipy_is_loaded_before_the_clock_starts(self) -> None:
        """The first SQP call must not spend the timeout on importing SciPy."""
        # A fresh interpreter, because this process has SciPy loaded already.
        script = """
import sys
import numpy as np
from ManipulaPy.kinematics import trac_ik

clock = trac_ik.time.perf_counter
loaded = []
trac_ik.time.perf_counter = lambda: (
    loaded.append("scipy.optimize" in sys.modules), clock())[1]
solver = trac_ik.TracIKSolver(
    lambda q: np.eye(4), lambda q: np.zeros((6, 1)), [(-1.0, 1.0)], 1)
solver.solve(np.eye(4), timeout=0.01)
sys.exit(0 if loaded[0] else 1)
"""
        run = subprocess.run(
            [sys.executable, "-c", script], capture_output=True, text=True
        )
        self.assertEqual(run.returncode, 0, run.stderr)


# =====================================================================
# _default_error_func — all three branches
# =====================================================================
class TestDefaultErrorFunc(unittest.TestCase, _RobotFixtureMixin):
    """Tests for _default_error_func."""

    def setUp(self) -> None:
        """Build a solver for _default_error_func tests."""
        self.solver = self._make_solver()

    def test_identical_poses_zero_error(self) -> None:
        """Identical poses should give ~zero error."""
        T = np.eye(4)
        V_err, rot_err, trans_err = self.solver._default_error_func(T, T)
        self.assertAlmostEqual(rot_err, 0.0, places=5)
        self.assertAlmostEqual(trans_err, 0.0, places=5)
        np.testing.assert_array_almost_equal(V_err, np.zeros(6), decimal=5)

    def test_pure_translation_error(self) -> None:
        """Only position differs — rotation error should be ~0."""
        T_curr = np.eye(4)
        T_des = np.eye(4)
        T_des[:3, 3] = [0.1, 0.2, 0.3]
        V_err, rot_err, trans_err = self.solver._default_error_func(T_curr, T_des)
        self.assertAlmostEqual(rot_err, 0.0, places=5)
        expected_dist = np.linalg.norm([0.1, 0.2, 0.3])
        self.assertAlmostEqual(trans_err, expected_dist, places=5)

    def test_small_rotation(self) -> None:
        """Small rotation (angle < 1e-6) — exercises small-angle branch."""
        T_curr = np.eye(4)
        T_des = np.eye(4)
        # Tiny rotation around z
        angle = 1e-8
        T_des[:3, :3] = np.array(
            [
                [np.cos(angle), -np.sin(angle), 0],
                [np.sin(angle), np.cos(angle), 0],
                [0, 0, 1],
            ]
        )
        V_err, rot_err, trans_err = self.solver._default_error_func(T_curr, T_des)
        self.assertLess(rot_err, 1e-5)

    def test_90_degree_rotation(self) -> None:
        """90° rotation — exercises general case branch."""
        T_curr = np.eye(4)
        T_des = np.eye(4)
        # 90° rotation around z-axis
        T_des[:3, :3] = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1.0]])
        V_err, rot_err, trans_err = self.solver._default_error_func(T_curr, T_des)
        self.assertAlmostEqual(rot_err, np.pi / 2, places=3)
        self.assertAlmostEqual(trans_err, 0.0, places=5)

    def test_180_degree_rotation(self) -> None:
        """180° rotation — exercises near-pi branch."""
        T_curr = np.eye(4)
        T_des = np.eye(4)
        # 180° around z-axis
        T_des[:3, :3] = np.array([[-1, 0, 0], [0, -1, 0], [0, 0, 1.0]])
        V_err, rot_err, trans_err = self.solver._default_error_func(T_curr, T_des)
        self.assertAlmostEqual(rot_err, np.pi, places=3)

    def test_180_degree_around_x(self) -> None:
        """180° around x — exercises near-pi branch with k=2 (z-axis dominant)."""
        T_curr = np.eye(4)
        T_des = np.eye(4)
        T_des[:3, :3] = np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1.0]])
        V_err, rot_err, trans_err = self.solver._default_error_func(T_curr, T_des)
        self.assertAlmostEqual(rot_err, np.pi, places=3)

    def test_180_degree_around_y(self) -> None:
        """180° around y — exercises near-pi branch with k=0 or k=2."""
        T_curr = np.eye(4)
        T_des = np.eye(4)
        T_des[:3, :3] = np.array([[-1, 0, 0], [0, 1, 0], [0, 0, -1.0]])
        V_err, rot_err, trans_err = self.solver._default_error_func(T_curr, T_des)
        self.assertAlmostEqual(rot_err, np.pi, places=3)

    def test_rotation_error_near_the_target_on_tpu(self) -> None:
        """TPU kinematics leave the trace about 1e-8 off.

        arccos turns that into 1.5e-4 rad, above the default ``eomg``, so a
        solved pose was reported as a failure.
        """
        angle = 5e-5
        T_curr = np.eye(4)
        T_curr[:2, :2] = [[1, angle], [-angle, 1]]  # cos(angle) = 1 - 1.25e-9
        T_curr[2, 2] -= 2e-8
        on_tpu = "ManipulaPy.kinematics.ik._is_jax_on_tpu"
        with patch(on_tpu, return_value=True):
            _, rot_err, _ = self.solver._default_error_func(T_curr, np.eye(4))
        self.assertAlmostEqual(float(rot_err), angle, places=8)

    def test_half_turn_error_points_the_short_way(self) -> None:
        """Just short of a half turn in -z, the error must not point to +z.

        A joint limited to [-pi, 0] was pushed against its limit.
        """
        angle = -np.pi + 5e-7
        T_des = np.eye(4)
        T_des[:2, :2] = [
            [np.cos(angle), -np.sin(angle)],
            [np.sin(angle), np.cos(angle)],
        ]
        V_err, rot_err, _ = self.solver._default_error_func(np.eye(4), T_des)
        np.testing.assert_allclose(V_err[:3], [0, 0, angle], atol=1e-6)
        self.assertAlmostEqual(float(rot_err), -angle, places=6)


# =====================================================================
# Delegating helpers (_workspace_heuristic, _midpoint, _random, _clip)
# =====================================================================
class TestDelegatingHelpers(unittest.TestCase, _RobotFixtureMixin):
    """Verify the helpers delegate to ik_helpers correctly."""

    def setUp(self) -> None:
        """Build a solver and reachable target for delegating-helper tests."""
        self.solver = self._make_solver()
        self.T_desired, _ = self._reachable_target()

    def test_workspace_heuristic_shape(self) -> None:
        """Workspace-heuristic guess should have shape (6,)."""
        guess = self.solver._workspace_heuristic(self.T_desired)
        self.assertEqual(guess.shape, (6,))

    def test_midpoint_guess_shape(self) -> None:
        """Midpoint guess should have shape (6,) and be zero for symmetric limits."""
        guess = self.solver._midpoint_guess()
        self.assertEqual(guess.shape, (6,))
        # For symmetric limits (-pi, pi), midpoint should be 0
        np.testing.assert_array_almost_equal(guess, np.zeros(6))

    def test_random_guess_within_limits(self) -> None:
        """Random guesses should always lie within the joint limits."""
        for _ in range(10):
            guess = self.solver._random_guess()
            for i, (mn, mx) in enumerate(self.solver.joint_limits):
                if mn is not None:
                    self.assertGreaterEqual(guess[i], mn)
                if mx is not None:
                    self.assertLessEqual(guess[i], mx)

    def test_clip_to_limits(self) -> None:
        """Out-of-range angles should be clipped to the joint limits."""
        theta = np.array([10.0, -10.0, 0.0, 0.0, 0.0, 0.0])
        clipped = self.solver._clip_to_limits(theta)
        self.assertAlmostEqual(clipped[0], np.pi)
        self.assertAlmostEqual(clipped[1], -np.pi)


# =====================================================================
# trac_ik_solve convenience function
# =====================================================================
class TestTracIKSolveConvenience(unittest.TestCase, _RobotFixtureMixin):
    """Tests for the module-level trac_ik_solve() function."""

    def setUp(self) -> None:
        """Build robot and reachable target for trac_ik_solve() tests."""
        self.robot = self._make_robot()
        self.T_desired, self.theta_known = self._reachable_target(self.robot)

    def test_convenience_function_success(self) -> None:
        """trac_ik_solve() should succeed for a reachable target with theta0."""
        theta, success, solve_time = trac_ik_solve(
            self.robot, self.T_desired, theta0=self.theta_known, timeout=2.0
        )
        self.assertTrue(success)
        self.assertEqual(theta.shape, (6,))

    def test_convenience_function_no_theta0(self) -> None:
        """trac_ik_solve() without theta0 should still return a (6,) result."""
        theta, success, solve_time = trac_ik_solve(
            self.robot, self.T_desired, timeout=2.0
        )
        self.assertEqual(theta.shape, (6,))
        self.assertGreater(solve_time, 0.0)


# =====================================================================
# SerialManipulator.trac_ik() integration
# =====================================================================
class TestSerialManipulatorTracIK(unittest.TestCase, _RobotFixtureMixin):
    """Test the trac_ik() method on SerialManipulator."""

    def setUp(self) -> None:
        """Build robot and reachable target for SerialManipulator.trac_ik() tests."""
        self.robot = self._make_robot()
        self.T_desired, self.theta_known = self._reachable_target(self.robot)

    def test_method_returns_tuple(self) -> None:
        """trac_ik() should return a 3-element tuple."""
        result = self.robot.trac_ik(
            self.T_desired, theta0=self.theta_known, timeout=2.0
        )
        self.assertIsInstance(result, tuple)
        self.assertEqual(len(result), 3)

    def test_method_success(self) -> None:
        """trac_ik() should succeed for a reachable target."""
        theta, success, solve_time = self.robot.trac_ik(
            self.T_desired, theta0=self.theta_known, timeout=2.0
        )
        self.assertTrue(success)

    def test_method_with_list_theta0(self) -> None:
        """Should accept list as theta0."""
        theta, success, _ = self.robot.trac_ik(
            self.T_desired, theta0=[0.1, 0.2, -0.3, 0.4, -0.5, 0.6], timeout=2.0
        )
        self.assertTrue(success)


if __name__ == "__main__":
    unittest.main()
