#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""
Public-API return-contract freeze test - ManipulaPy.

This is a HARD INVARIANT for the v1.4 swappable-backend refactor. Under the
DEFAULT (NumPy) backend, every public entry point below must keep both its
signature AND its return type/shape/dtype. The real failure mode the refactor
must not introduce is return-type/dtype drift (e.g. a torch.Tensor or a
float32 array leaking out where consumers - notably the downstream ROS2
wrapper - expect a float64 np.ndarray). Signatures alone are not enough.

The golden contract lives in tests/data/api_contract_golden.json. To regenerate
it (only when a change is intentional), run this module as a script:

    NUMBA_DISABLE_CUDA=1 MPLBACKEND=Agg \
        .venv/bin/python -m tests.test_public_api_freeze --regen

The test rebuilds the live contract with the same deterministic fixtures and
asserts equality per symbol, printing a readable unified diff naming the symbol
and which facet (signature / annotation source / return type / shape / dtype)
drifted.

Copyright (c) 2025 Mohamed Aboelnasr
Licensed under the GNU Affero General Public License v3.0 or later (AGPL-3.0-or-later)
"""

import dataclasses
import difflib
import importlib.util
import inspect
import json
import os
import sys
import warnings
from math import pi
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import numpy as np

from ManipulaPy.dynamics import ManipulatorDynamics
from ManipulaPy.kinematics import SerialManipulator
from ManipulaPy.motion_planner import plan_motion
from ManipulaPy.path_planning import OptimizedTrajectoryPlanning
from ManipulaPy.singularity import Singularity
from ManipulaPy.trac_ik import TracIKSolver, trac_ik_solve
from tests._signature_norm import (
    _SHAPE_SPELLINGS,
    UNAVAILABLE_ANNOTATION_SOURCES,
    annotation_sources,
    canonical_signature,
)

GOLDEN_PATH = Path(__file__).parent / "data" / "api_contract_golden.json"


# ---------------------------------------------------------------------------
# Contract description helpers
# ---------------------------------------------------------------------------


def _fqcn(value: Any) -> str:
    """Fully-qualified class name of a value (e.g. ``numpy.ndarray``)."""
    tp = type(value)
    module = tp.__module__
    if module == "builtins":
        return tp.__qualname__
    return f"{module}.{tp.__qualname__}"


def describe(value: Any) -> Dict[str, Any]:
    """Describe a return value's type and (for arrays) shape/dtype.

    Recurses into tuples, lists, dicts and dataclasses so a dtype drift buried
    inside a trajectory dict or an IK result tuple is still captured.
    """
    entry: Dict[str, Any] = {"type": _fqcn(value)}
    if isinstance(value, np.ndarray):
        entry["shape"] = list(value.shape)
        entry["dtype"] = str(value.dtype)
    elif isinstance(value, np.generic):
        # NumPy scalar (e.g. np.float64, np.bool_) - dtype is the contract.
        entry["dtype"] = str(value.dtype)
    elif isinstance(value, (tuple, list)):
        entry["elements"] = [describe(v) for v in value]
    elif isinstance(value, dict):
        entry["items"] = {str(k): describe(v) for k, v in sorted(value.items())}
    elif dataclasses.is_dataclass(value):
        entry["fields"] = {
            f.name: describe(getattr(value, f.name)) for f in dataclasses.fields(value)
        }
    return entry


def _signature_str(fn: Callable[..., Any]) -> str:
    """Stable string form of a callable's signature.

    Canonicalised because ``NDArray[np.float64]`` renders NumPy's own shape
    type-parameter, which NumPy respelled across the 2.x line (``Any`` ->
    ``tuple[int, ...]`` -> ``tuple[Any, ...]``). That slot carries no
    ManipulaPy signal - see tests/_signature_norm.py. The information the
    canonicalisation discards is frozen separately as the ``annotations``
    facet, which records the annotation source the author actually wrote.
    """
    return canonical_signature(str(inspect.signature(fn)))


# ---------------------------------------------------------------------------
# Deterministic robot fixtures (mirror test_kinematics.py / test_dynamics.py)
# ---------------------------------------------------------------------------


def _screw_axes() -> np.ndarray:
    """Space-frame screw axes for the shared 6-DOF test robot, shape (6, 6)."""
    return np.array(
        [
            [0, 0, 1, 0, 0, 0],
            [0, -1, 0, -0.089, 0, 0],
            [0, -1, 0, -0.089, 0, 0.425],
            [0, -1, 0, -0.089, 0, 0.817],
            [1, 0, 0, 0, 0.109, 0],
            [0, -1, 0, -0.089, 0, 0.817],
        ],
        dtype=float,
    ).T


def _home_pose() -> np.ndarray:
    """Home configuration transform (4, 4) for the shared test robot."""
    return np.array(
        [[1, 0, 0, 0.817], [0, 1, 0, 0], [0, 0, 1, 0.191], [0, 0, 0, 1]], dtype=float
    )


def build_serial_manipulator() -> SerialManipulator:
    """Construct the shared 6-DOF SerialManipulator fixture."""
    s_list = _screw_axes()
    return SerialManipulator(
        M_list=_home_pose(),
        omega_list=s_list[:3, :],
        S_list=s_list,
        B_list=s_list.copy(),
        joint_limits=[(-pi, pi)] * 6,
    )


def build_dynamics() -> ManipulatorDynamics:
    """Construct the shared 6-DOF ManipulatorDynamics fixture."""
    s_list = _screw_axes()
    glist = np.stack(
        [np.eye(6, dtype=float) * (1.0 + i * 0.1) for i in range(6)], axis=0
    )
    return ManipulatorDynamics(
        M_list=_home_pose(),
        omega_list=None,
        r_list=None,
        b_list=None,
        S_list=s_list,
        B_list=s_list.copy(),
        Glist=glist,
    )


# ---------------------------------------------------------------------------
# Contract construction
# ---------------------------------------------------------------------------


def build_contract() -> Dict[str, Dict[str, Any]]:
    """Call every scoped public symbol once and record its frozen facets.

    All inputs are deterministic (fixed joint configurations, no RNG dependence
    in the recorded facets) and every call is routed through the default NumPy
    CPU path.
    """
    theta = np.array([0.1, 0.2, -0.3, 0.4, -0.5, 0.6], dtype=float)
    theta2 = theta + 0.2
    dtheta = np.full(6, 0.05, dtype=float)
    ddtheta = np.full(6, 0.01, dtype=float)
    g_vec = np.array([0.0, 0.0, -9.81], dtype=float)
    ftip = np.zeros(6, dtype=float)

    robot = build_serial_manipulator()
    dyn = build_dynamics()
    sing = Singularity(robot)

    T_desired = robot.forward_kinematics(theta)

    trac_solver = TracIKSolver(
        fk_func=lambda th: robot.forward_kinematics(th, frame="space"),
        jacobian_func=lambda th: robot.jacobian(th, frame="space"),
        joint_limits=robot.joint_limits,
        n_joints=6,
    )

    planner = OptimizedTrajectoryPlanning(
        robot,
        "nonexistent.urdf",  # CollisionChecker fails -> None; CPU path unaffected
        dyn,
        [(-pi, pi)] * 6,
        use_cuda=False,
    )

    # A tiny CPU joint trajectory reused as input for the derivative/ID methods.
    joint_traj = planner.joint_trajectory(theta, theta2, 1.0, 8, 5)
    pos = joint_traj["positions"]
    vel = joint_traj["velocities"]
    acc = joint_traj["accelerations"]
    num_steps = pos.shape[0]
    taumat = np.zeros((num_steps, 6), dtype=float)
    ftipmat = np.zeros((num_steps, 6), dtype=float)

    # (symbol_name, bound_callable, call) — call is a zero-arg thunk so heavy or
    # RNG-driven solvers run exactly once and only their type facets are frozen.
    specs: List[Tuple[str, Callable[..., Any], Callable[[], Any]]] = [
        (
            "SerialManipulator.forward_kinematics",
            robot.forward_kinematics,
            lambda: robot.forward_kinematics(theta),
        ),
        (
            "SerialManipulator.jacobian",
            robot.jacobian,
            lambda: robot.jacobian(theta),
        ),
        (
            "SerialManipulator.end_effector_velocity",
            robot.end_effector_velocity,
            lambda: robot.end_effector_velocity(theta, dtheta),
        ),
        (
            "SerialManipulator.iterative_inverse_kinematics",
            robot.iterative_inverse_kinematics,
            lambda: robot.iterative_inverse_kinematics(
                T_desired, theta.copy(), max_iterations=50
            ),
        ),
        (
            "SerialManipulator.robust_inverse_kinematics",
            robot.robust_inverse_kinematics,
            lambda: robot.robust_inverse_kinematics(
                T_desired, max_attempts=1, max_iterations=100
            ),
        ),
        (
            "SerialManipulator.smart_inverse_kinematics",
            robot.smart_inverse_kinematics,
            lambda: robot.smart_inverse_kinematics(
                T_desired, max_iterations=100, auto_fallback=False
            ),
        ),
        (
            "SerialManipulator.trac_ik",
            robot.trac_ik,
            lambda: robot.trac_ik(T_desired, theta0=theta.copy(), timeout=0.05),
        ),
        (
            "ManipulatorDynamics.mass_matrix",
            dyn.mass_matrix,
            lambda: dyn.mass_matrix(theta),
        ),
        (
            "ManipulatorDynamics.velocity_quadratic_forces",
            dyn.velocity_quadratic_forces,
            lambda: dyn.velocity_quadratic_forces(theta, dtheta),
        ),
        (
            "ManipulatorDynamics.gravity_forces",
            dyn.gravity_forces,
            lambda: dyn.gravity_forces(theta, g_vec),
        ),
        (
            "ManipulatorDynamics.inverse_dynamics",
            dyn.inverse_dynamics,
            lambda: dyn.inverse_dynamics(theta, dtheta, ddtheta, g_vec, ftip),
        ),
        (
            "ManipulatorDynamics.forward_dynamics",
            dyn.forward_dynamics,
            lambda: dyn.forward_dynamics(theta, dtheta, ddtheta, g_vec, ftip),
        ),
        (
            "Singularity.singularity_analysis",
            sing.singularity_analysis,
            lambda: sing.singularity_analysis(theta),
        ),
        (
            "Singularity.near_singularity_detection",
            sing.near_singularity_detection,
            lambda: sing.near_singularity_detection(theta),
        ),
        (
            "Singularity.condition_number",
            sing.condition_number,
            lambda: sing.condition_number(theta),
        ),
        (
            "trac_ik.TracIKSolver.solve",
            trac_solver.solve,
            lambda: trac_solver.solve(T_desired, theta0=theta.copy(), timeout=0.05),
        ),
        (
            "trac_ik.trac_ik_solve",
            trac_ik_solve,
            lambda: trac_ik_solve(robot, T_desired, theta0=theta.copy(), timeout=0.05),
        ),
        (
            "OptimizedTrajectoryPlanning.joint_trajectory",
            planner.joint_trajectory,
            lambda: planner.joint_trajectory(theta, theta2, 1.0, 8, 5),
        ),
        (
            "OptimizedTrajectoryPlanning.cartesian_trajectory",
            planner.cartesian_trajectory,
            lambda: planner.cartesian_trajectory(
                robot.forward_kinematics(theta),
                robot.forward_kinematics(theta2),
                1.0,
                8,
                5,
            ),
        ),
        (
            "OptimizedTrajectoryPlanning.calculate_derivatives",
            planner.calculate_derivatives,
            lambda: planner.calculate_derivatives(pos, 0.1),
        ),
        (
            "OptimizedTrajectoryPlanning.inverse_dynamics_trajectory",
            planner.inverse_dynamics_trajectory,
            lambda: planner.inverse_dynamics_trajectory(pos, vel, acc),
        ),
        (
            "OptimizedTrajectoryPlanning.forward_dynamics_trajectory",
            planner.forward_dynamics_trajectory,
            lambda: planner.forward_dynamics_trajectory(
                theta, dtheta, taumat, g_vec, ftipmat, 0.1, 1
            ),
        ),
        (
            "motion_planner.plan_motion",
            plan_motion,
            lambda: plan_motion(
                theta,
                theta2,
                lambda q: True,
                joint_limits=[(-pi, pi)] * 6,
                velocity_limits=np.ones(6),
                acceleration_limits=np.full(6, 2.0),
                seed=0,
            ),
        ),
    ]

    contract: Dict[str, Dict[str, Any]] = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for name, fn, call in specs:
            result = call()
            contract[name] = {
                "signature": _signature_str(fn),
                "annotations": annotation_sources(fn),
                "return": describe(result),
            }
    return contract


# ---------------------------------------------------------------------------
# Diffing
# ---------------------------------------------------------------------------


def _leaf_diffs(path: str, golden: Any, live: Any, out: List[str]) -> None:
    """Collect ``path: golden != live`` leaf differences between two facets."""
    if isinstance(golden, dict) and isinstance(live, dict):
        for key in sorted(set(golden) | set(live)):
            child = f"{path}.{key}" if path else key
            if key not in golden:
                out.append(f"{child}: <missing> != {live[key]!r}")
            elif key not in live:
                out.append(f"{child}: {golden[key]!r} != <missing>")
            else:
                _leaf_diffs(child, golden[key], live[key], out)
    elif isinstance(golden, list) and isinstance(live, list):
        if len(golden) != len(live):
            out.append(f"{path}.length: {len(golden)} != {len(live)}")
        for i, (g, l) in enumerate(zip(golden, live)):
            _leaf_diffs(f"{path}[{i}]", g, l, out)
    elif golden != live:
        out.append(f"{path}: {golden!r} != {live!r}")


def _symbol_report(name: str, golden: Dict[str, Any], live: Dict[str, Any]) -> str:
    """Human-readable report for one drifted symbol: facets + unified diff."""
    facets: List[str] = []
    _leaf_diffs("", golden, live, facets)

    golden_json = json.dumps(golden, indent=2, sort_keys=True).splitlines()
    live_json = json.dumps(live, indent=2, sort_keys=True).splitlines()
    udiff = "\n".join(
        difflib.unified_diff(
            golden_json,
            live_json,
            fromfile=f"golden/{name}",
            tofile=f"live/{name}",
            lineterm="",
        )
    )
    facet_lines = "\n".join(f"    - {f}" for f in facets)
    return f"\nSYMBOL DRIFT: {name}\n  drifted facets:\n{facet_lines}\n{udiff}"


# ---------------------------------------------------------------------------
# Test
# ---------------------------------------------------------------------------


def test_public_api_return_contract() -> None:
    """Every scoped public symbol must match its frozen signature + return facets."""
    assert GOLDEN_PATH.exists(), (
        f"Golden contract missing at {GOLDEN_PATH}. Regenerate with:\n"
        f"    NUMBA_DISABLE_CUDA=1 MPLBACKEND=Agg .venv/bin/python "
        f"-m tests.{Path(__file__).stem} --regen"
    )

    golden = json.loads(GOLDEN_PATH.read_text())
    # Normalise the golden side too: a golden frozen under a different NumPy
    # carries a different ndarray shape spelling, which is not API drift.
    for entry in golden.values():
        entry["signature"] = canonical_signature(entry["signature"])
    live = build_contract()

    problems: List[str] = []

    missing = sorted(set(golden) - set(live))
    for name in missing:
        problems.append(f"\nSYMBOL MISSING FROM LIVE CONTRACT: {name}")

    extra = sorted(set(live) - set(golden))
    for name in extra:
        problems.append(f"\nSYMBOL NOT IN GOLDEN (add via --regen): {name}")

    for name in sorted(set(golden) & set(live)):
        if golden[name] != live[name]:
            problems.append(_symbol_report(name, golden[name], live[name]))

    assert not problems, (
        f"Public API contract drift detected in {len(problems)} symbol(s). "
        f"If intentional, regenerate the golden file.\n" + "\n".join(problems)
    )


# ---------------------------------------------------------------------------
# Normaliser guards
#
# Only one NumPy version is installed on any given machine, so the cross-version
# property cannot be observed by simply running the suite. Instead the other
# NumPy spellings of ``NDArray[np.float64]`` are constructed here as alias
# objects and rendered through real ``inspect.Signature`` instances, which is
# byte-for-byte what a different NumPy would hand ``inspect.formatannotation``.
# ---------------------------------------------------------------------------


# The three shape type-parameters NumPy 2.x has shipped for ``NDArray``.
_SHAPE_PARAMS = (
    Any,  # numpy 2.0 / 2.1
    tuple[int, ...],  # numpy 2.2
    tuple[Any, ...],  # numpy >= 2.3
)


def _ndarray_float64_spellings() -> List[Any]:
    """Every ``NDArray[np.float64]`` alias object NumPy 2.x has handed out.

    numpy >= 2.5 has no shape slot to vary: NDArray is a PEP 695 ``type`` alias
    that renders by name. That syntax needs Python 3.12, so NumPy 2.5 (and the
    spelling) only exist there; on 3.12+ the alias is rebuilt with the same
    construct NumPy uses, so the rendering does not depend on the installed
    NumPy.
    """
    spellings: List[Any] = [
        np.ndarray[shape, np.dtype[np.float64]] for shape in _SHAPE_PARAMS
    ]
    if sys.version_info >= (3, 12):
        import typing

        scalar = typing.TypeVar("ScalarT")
        ndarray_alias = typing.TypeAliasType(
            "NDArray",
            np.ndarray[tuple[Any, ...], np.dtype[scalar]],
            type_params=(scalar,),
        )
        spellings.append(ndarray_alias[np.float64])  # numpy >= 2.5
    return spellings


def _rendered_signature(annotation: Any) -> str:
    """Render a probe signature that uses ``annotation`` bare and nested.

    Both placements matter: ``inspect.formatannotation`` strips the ``typing.``
    prefix only for annotations whose outermost object lives in ``typing``, so
    the bare return annotation and the ``Optional``-wrapped parameter render the
    same alias two different ways.
    """

    def probe(arr, opt=None, pair=None, flag="space"):
        raise NotImplementedError

    probe.__annotations__ = {
        "arr": annotation,
        "opt": Optional[annotation],
        "pair": Tuple[annotation, bool],
        "flag": str,
        "return": annotation,
    }
    return str(inspect.signature(probe))


def test_normaliser_collapses_numpy_shape_spellings() -> None:
    """All NumPy 2.x ndarray shape spellings must normalise to one string."""
    variants = [
        "numpy.ndarray[Any, numpy.dtype[numpy.float64]]",
        "numpy.ndarray[typing.Any, numpy.dtype[numpy.float64]]",
        "numpy.ndarray[tuple[int, ...], numpy.dtype[numpy.float64]]",
        "numpy.ndarray[tuple[Any, ...], numpy.dtype[numpy.float64]]",
        "numpy.ndarray[tuple[typing.Any, ...], numpy.dtype[numpy.float64]]",
        "NDArray[numpy.float64]",
    ]
    normalised = {canonical_signature(v) for v in variants}
    assert len(normalised) == 1, f"spellings did not converge: {normalised}"


def test_normaliser_collapses_rendered_signatures_across_numpy_versions() -> None:
    """Real signatures rendered under every NumPy spelling must converge."""
    spellings = _ndarray_float64_spellings()
    rendered = [_rendered_signature(annotation) for annotation in spellings]
    # Sanity: the raw renderings really do differ, i.e. the bug is reproduced
    # here rather than the test passing because nothing varied.
    assert len(set(rendered)) == len(spellings), rendered

    normalised = {canonical_signature(text) for text in rendered}
    assert len(normalised) == 1, f"spellings did not converge: {normalised}"


def test_normaliser_is_a_noop_on_the_checked_in_golden() -> None:
    """The frozen golden must survive normalisation byte-for-byte."""
    golden = json.loads(GOLDEN_PATH.read_text())
    for name, entry in golden.items():
        assert canonical_signature(entry["signature"]) == entry["signature"], name


def test_normaliser_still_reports_real_signature_drift() -> None:
    """Genuine signature changes must remain visible after normalisation."""
    base = _rendered_signature(np.ndarray[tuple[int, ...], np.dtype[np.float64]])

    drifted = {
        # Real API changes the freeze exists to catch.
        "added parameter": base.replace("flag: str", "flag: str, extra: int"),
        "removed parameter": base.replace(", flag: str = 'space'", ""),
        "renamed parameter": base.replace("arr:", "array:"),
        "changed default": base.replace("= 'space'", "= 'body'"),
        "changed non-NumPy type": base.replace("flag: str", "flag: int"),
        # The two that matter most for the swappable-backend refactor: the
        # normaliser rewrites only the shape slot, so dtype drift and a
        # torch.Tensor leaking out are both still fully visible.
        "changed ndarray dtype": base.replace("numpy.float64", "numpy.float32"),
        "ndarray return replaced": base.replace(
            "-> numpy.ndarray[tuple[int, ...], numpy.dtype[numpy.float64]]",
            "-> torch.Tensor",
        ),
    }

    canonical_base = canonical_signature(base)
    for label, variant in drifted.items():
        assert variant != base, f"negative control {label!r} changed nothing"
        assert (
            canonical_signature(variant) != canonical_base
        ), f"normalisation hid real drift: {label}"

    # The numpy >= 2.5 name form is expanded by its own rule, so check that
    # rule keeps the same two drifts visible.
    bare = "(arr: NDArray[numpy.float64]) -> NDArray[numpy.float64]"
    bare_drifted = {
        "changed ndarray dtype": bare.replace("numpy.float64", "numpy.float32"),
        "ndarray return replaced": bare.replace(
            "-> NDArray[numpy.float64]", "-> torch.Tensor"
        ),
    }
    for label, variant in bare_drifted.items():
        assert variant != bare, f"negative control {label!r} changed nothing"
        assert canonical_signature(variant) != canonical_signature(
            bare
        ), f"normalisation hid real drift in the NumPy 2.5 spelling: {label}"


def test_normaliser_collapses_union_spellings_across_python_versions() -> None:
    """Python 3.14 renders ``Union``/``Optional`` as ``X | Y``; 3.13 and earlier
    as ``Union[X, Y]`` / ``Optional[X]``. Both normalise to the older spelling,
    which the golden holds, and a real change inside a union stays visible."""

    def probe(arr, opt=None, many=None, pair=None, flag="a | b"):
        raise NotImplementedError

    probe.__annotations__ = {
        "arr": Union[int, List[float]],
        "opt": Optional[int],
        "many": Union[int, List[float], None],
        "pair": Tuple[Optional[int], bool],
        "flag": str,
        "return": Optional[Tuple[int, bool]],
    }
    expected = (
        "(arr: Union[int, List[float]], opt: Optional[int] = None, "
        "many: Union[int, List[float], NoneType] = None, "
        "pair: Tuple[Optional[int], bool] = None, flag: str = 'a | b') "
        "-> Optional[Tuple[int, bool]]"
    )
    # Rendered by the running interpreter, so this is the 3.14 rewrite on 3.14
    # and a no-op elsewhere.
    assert canonical_signature(str(inspect.signature(probe))) == expected
    # The Python 3.14 rendering, spelled out, on every interpreter.
    py314 = (
        "(arr: int | List[float], opt: int | None = None, "
        "many: int | List[float] | None = None, "
        "pair: Tuple[int | None, bool] = None, flag: str = 'a | b') "
        "-> Tuple[int, bool] | None"
    )
    assert canonical_signature(py314) == expected

    for label, variant in {
        "changed union member": py314.replace("opt: int | None", "opt: float | None"),
        "dropped None": py314.replace("opt: int | None", "opt: int"),
        "added union member": py314.replace("arr: int |", "arr: int | str |"),
    }.items():
        assert variant != py314, f"negative control {label!r} changed nothing"
        assert canonical_signature(variant) != expected, label


# ---------------------------------------------------------------------------
# Annotation-source facet
#
# The canonicalisation above is deliberately lossy: six spellings map onto one
# string. A NumPy upgrade and an author rewriting the annotation by hand
# therefore render byte-identically, so the rendered signature cannot tell them
# apart - and the second is real API drift (``NDArray[np.float64]`` ->
# ``np.ndarray[Any, np.dtype[np.float64]]`` silently drops shape typing). The
# ``annotations`` facet closes that hole by freezing what the author wrote,
# read back from the AST. The probes below are real modules loaded from disk,
# so the difference under test is a genuine source-level edit rather than a
# patched ``__annotations__``.
# ---------------------------------------------------------------------------


_PROBE_MODULE = '''\
import typing
from typing import Any, List, Union

import numpy as np
from numpy.typing import NDArray


def forward_kinematics(thetalist: {annotation}, frame: str = "space") -> {annotation}:
    """Probe standing in for a public ManipulaPy entry point."""
    return thetalist
'''


def _load_probe(tmp_path: Path, name: str, annotation: str) -> Callable[..., Any]:
    """Import a throwaway module whose annotation is written as ``annotation``."""
    path = tmp_path / f"{name}.py"
    path.write_text(_PROBE_MODULE.format(annotation=annotation))
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.forward_kinematics


def test_annotation_facet_reports_hand_written_ndarray_respelling(tmp_path) -> None:
    """Rewriting ``NDArray[np.float64]`` as a bare ndarray alias is drift."""
    frozen = _load_probe(tmp_path, "probe_frozen", "NDArray[np.float64]")
    drifted = _load_probe(
        tmp_path, "probe_drifted", "np.ndarray[Any, np.dtype[np.float64]]"
    )

    # This is a real edit, not a no-op. Assert that against the source, which
    # is the same on every NumPy: whether the two spellings also *render*
    # differently is itself version-dependent -- NumPy >= 2.2 renders NDArray
    # with a tuple shape and NumPy >= 2.5 by name, so the canonical rewrite
    # collapses them, while NumPy 2.0/2.1 already render it as the bare ``Any``
    # form the edit spells out, so they coincide before normalisation ever runs.
    assert inspect.getsource(frozen) != inspect.getsource(drifted)
    # Either way the rendered signature cannot report the edit, which is the
    # price paid for the cross-version fix and the reason the facet exists.
    assert _signature_str(frozen) == _signature_str(drifted)

    sources_frozen = annotation_sources(frozen)
    sources_drifted = annotation_sources(drifted)
    assert sources_frozen != sources_drifted, "annotation facet hid real drift"
    assert sources_frozen["return"] == "NDArray[np.float64]"
    assert sources_drifted["return"] == "np.ndarray[Any, np.dtype[np.float64]]"


def test_annotation_facet_separates_every_collapsed_shape_spelling(tmp_path) -> None:
    """Swapping any collapsed shape spelling for another must be reported.

    Imported from the normaliser rather than restated so the negative control
    provably covers every spelling the rewrite collapses, including ones added
    later.
    """
    probes = {
        spelling: _load_probe(
            tmp_path,
            f"probe_shape_{index}",
            f"np.ndarray[{spelling}, np.dtype[np.float64]]",
        )
        for index, spelling in enumerate(_SHAPE_SPELLINGS)
    }

    # Intended and load-bearing: the rendered signature collapses all of them,
    # which is what keeps a NumPy upgrade from being reported as drift.
    assert len({_signature_str(fn) for fn in probes.values()}) == 1

    # Required: the source facet keeps all of them apart, so an author who
    # swaps one for another does not slip through that collapse.
    facets = {
        spelling: json.dumps(annotation_sources(fn), sort_keys=True)
        for spelling, fn in probes.items()
    }
    assert len(set(facets.values())) == len(_SHAPE_SPELLINGS), facets


def test_annotation_facet_survives_a_reflowed_annotation(tmp_path) -> None:
    """Rewrapping a long annotation across lines must not be reported."""
    flat = _load_probe(
        tmp_path, "probe_flat", "Union[NDArray[np.float64], List[float]]"
    )
    reflowed = _load_probe(
        tmp_path,
        "probe_reflowed",
        "Union[\n        NDArray[np.float64],\n        List[float],\n    ]",
    )
    assert annotation_sources(flat) == annotation_sources(reflowed)


def test_annotation_facet_carries_no_numpy_version_variant_text() -> None:
    """The frozen facet must not reintroduce cross-version false positives.

    Every frozen annotation is the source ManipulaPy wrote, which never spells
    an ndarray shape parameter - that is the only slot NumPy respells - so no
    NumPy version can move these values.
    """
    golden = json.loads(GOLDEN_PATH.read_text())
    for name, entry in golden.items():
        for parameter, text in entry["annotations"].items():
            assert "ndarray[" not in text, f"{name}.{parameter}: {text}"


def test_annotation_facet_is_frozen_for_every_symbol() -> None:
    """No golden entry may record the source-unavailable sentinel."""
    golden = json.loads(GOLDEN_PATH.read_text())
    for name, entry in golden.items():
        assert "annotations" in entry, name
        assert entry["annotations"] != UNAVAILABLE_ANNOTATION_SOURCES, name


def test_annotation_sources_degrades_visibly_without_retrievable_source() -> None:
    """Unreadable source must record a sentinel, not an empty map."""

    def unannotated(x, y):
        return x

    # A C-implemented callable has no source to read back.
    assert annotation_sources(len) == UNAVAILABLE_ANNOTATION_SOURCES
    assert annotation_sources(np.dot) == UNAVAILABLE_ANNOTATION_SOURCES
    # "no annotations" must stay distinguishable from "source unavailable",
    # otherwise a symbol that stopped being introspectable would freeze as if
    # its annotations had merely been removed.
    assert annotation_sources(unannotated) == {}
    assert UNAVAILABLE_ANNOTATION_SOURCES != {}


def _regen() -> None:
    """Write the golden contract from the current live API."""
    GOLDEN_PATH.parent.mkdir(parents=True, exist_ok=True)
    contract = build_contract()
    GOLDEN_PATH.write_text(json.dumps(contract, indent=2, sort_keys=True) + "\n")
    print(f"Wrote {len(contract)} symbols to {GOLDEN_PATH}")


if __name__ == "__main__":
    os.environ.setdefault("NUMBA_DISABLE_CUDA", "1")
    os.environ.setdefault("MPLBACKEND", "Agg")
    if "--regen" in sys.argv:
        _regen()
    else:
        print("Pass --regen to (re)write the golden contract.", file=sys.stderr)
        sys.exit(2)
