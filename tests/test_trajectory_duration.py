#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Every public entry point requires a finite trajectory duration Tf > 0 (s).

The guard runs in Python before any backend or CUDA dispatch, so CPU and CUDA
reject the same values with the same error.
"""

import numpy as np
import pytest

from ManipulaPy import cuda_kernels
from ManipulaPy.backend import use_backend
from ManipulaPy.path_planning import OptimizedTrajectoryPlanning
from ManipulaPy.utils import CubicTimeScaling, QuinticTimeScaling

BAD_TF = [0, 0.0, -1.0, np.nan, np.inf, -np.inf, np.float32("nan"), None, "2.0"]
MESSAGE = "Tf must be a finite number > 0"

START = np.array([0.0, 0.1], dtype=np.float32)
END = np.array([1.0, 0.9], dtype=np.float32)
LIMITS = [(-2.0, 2.0), (-2.0, 2.0)]


def _pose(x):
    T = np.eye(4)
    T[0, 3] = x
    return T


def _planner(use_cuda=False):
    return OptimizedTrajectoryPlanning(
        None, "nonexistent.urdf", None, LIMITS, use_cuda=use_cuda
    )


ENTRY_POINTS = {
    "cubic": lambda Tf: CubicTimeScaling(Tf, 0.5),
    "quintic": lambda Tf: QuinticTimeScaling(Tf, 0.5),
    "joint": lambda Tf: _planner().joint_trajectory(START, END, Tf, 5, 3),
    "batch": lambda Tf: _planner().batch_joint_trajectory(
        START[None], END[None], Tf, 5, 3
    ),
    "cartesian": lambda Tf: _planner().cartesian_trajectory(
        _pose(0.0), _pose(1.0), Tf, 5, 3
    ),
    "cpu_fallback": lambda Tf: cuda_kernels.trajectory_cpu_fallback(
        START, END, Tf, 5, 3
    ),
    "monitored": lambda Tf: cuda_kernels.optimized_trajectory_generation_monitored(
        START, END, Tf, 5, 3
    ),
    "optimized": lambda Tf: cuda_kernels.optimized_trajectory_generation(
        START, END, Tf, 5, 3
    ),
    "optimized_batch": lambda Tf: cuda_kernels.optimized_batch_trajectory_generation(
        START[None], END[None], Tf, 5, 3
    ),
}


@pytest.mark.parametrize("Tf", BAD_TF, ids=repr)
@pytest.mark.parametrize("entry", ENTRY_POINTS)
def test_invalid_duration_raises(entry, Tf):
    with pytest.raises(ValueError, match=MESSAGE):
        ENTRY_POINTS[entry](Tf)


@pytest.mark.skipif(not cuda_kernels.CUDA_AVAILABLE, reason="needs a CUDA GPU")
@pytest.mark.parametrize("Tf", [0.0, -1.0, np.nan, np.inf])
def test_cuda_routed_planner_rejects_invalid_duration(Tf):
    pytest.importorskip("cupy")
    with use_backend("cupy"):
        planner = _planner(use_cuda=True)
        planner._should_use_gpu = lambda *args: True
        for call in (
            lambda: planner.joint_trajectory(START, END, Tf, 5, 3),
            lambda: planner.batch_joint_trajectory(START[None], END[None], Tf, 5, 3),
            lambda: planner.cartesian_trajectory(_pose(0.0), _pose(1.0), Tf, 5, 3),
        ):
            with pytest.raises(ValueError, match=MESSAGE):
                call()


@pytest.mark.parametrize("Tf", [2, 2.0, np.float32(2.0), np.array(2.0)], ids=repr)
def test_valid_duration_types_are_accepted(Tf):
    assert CubicTimeScaling(Tf, 1.0) == pytest.approx(0.5)
    assert QuinticTimeScaling(Tf, 1.0) == pytest.approx(0.5)


@pytest.mark.parametrize("scaling", [CubicTimeScaling, QuinticTimeScaling])
def test_time_scaling_stays_jax_traceable(scaling):
    jax = pytest.importorskip("jax")
    assert float(jax.jit(scaling)(2.0, 1.0)) == pytest.approx(0.5)
    # ds/dTf at the midpoint is negative: a longer motion has advanced less.
    assert float(jax.jit(jax.grad(scaling))(2.0, 1.0)) < 0.0
    with pytest.raises(ValueError, match=MESSAGE):
        scaling(jax.numpy.asarray(-1.0), 1.0)


@pytest.mark.parametrize("scaling", [CubicTimeScaling, QuinticTimeScaling])
def test_time_scaling_stays_torch_differentiable(scaling, recwarn):
    torch = pytest.importorskip("torch")
    if not isinstance(getattr(torch, "Tensor", None), type):
        pytest.skip("torch is a conftest stand-in")
    Tf = torch.tensor(2.0, requires_grad=True)
    scaling(Tf, torch.tensor(1.0)).backward()
    assert Tf.grad.item() < 0.0
    assert not [w for w in recwarn if "requires_grad" in str(w.message)]
    with pytest.raises(ValueError, match=MESSAGE):
        scaling(torch.tensor(-1.0), 1.0)
