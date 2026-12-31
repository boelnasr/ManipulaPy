"""Compatibility and pure-move guards for the SR10 simulation split."""

# ruff: noqa: SIM905 - string snapshots mirror the established SR8 guards.

import ast
import hashlib
import importlib
import inspect
import pickle
import textwrap
import types
from unittest import mock

import pytest

import ManipulaPy.sim as package
import ManipulaPy.sim.simulation as implementation
from tests._class_namespace import class_namespace

PACKAGE_NAMES = frozenset(
    """
    Any List ManipulatorController Optional Sequence Simulation Tuple
    _PYBULLET_AVAILABLE logging np os p plt pybullet_data simulation time tp
    """.split()
)
IMPLEMENTATION_NAMES = frozenset(
    """
    Any List ManipulatorController Optional Sequence Simulation Tuple
    _PYBULLET_AVAILABLE _check_pybullet_available get_backend logging np os p plt
    pybullet_data time tp
    """.split()
)
CLASS_NAMES = frozenset(
    """
    __del__ __dict__ __doc__ __init__ __module__ __weakref__
    _add_trajectory_markers _capsule_line _connect_client
    add_additional_parameters add_joint_parameters add_reset_button check_collisions
    clear_trajectory_visualization close_simulation connect_simulation
    disconnect_simulation get_joint_parameters get_joint_positions
    initialize_planner_and_controller initialize_robot manual_control plot_trajectory
    plot_trajectory_in_scene run run_controller run_trajectory save_joint_states
    set_joint_positions set_robot_models setup_logger setup_simulation
    simulate_robot_motion simulate_robot_with_desired_angles step_simulation
    update_simulation_parameters
    """.split()
)
RUNTIME_NAMES = frozenset(
    """
    _FORWARDED_RUNTIME_NAMES _ModuleType _PYBULLET_AVAILABLE
    _SimCompatibilityModule _check_pybullet_available _install_compatibility_proxy
    _sys get_backend p pybullet_data
    """.split()
)
RENDERING_NAMES = frozenset(
    """List Optional Sequence _RenderingConcern _runtime client np plt""".split()
)
CONTROLLERS_NAMES = frozenset(
    """
    Any List ManipulatorController Optional Sequence _ControlConcern _runtime np tp
    """.split()
)
METHOD_OWNERS = {
    "_capsule_line": "rendering",
    "plot_trajectory": "rendering",
    "_add_trajectory_markers": "rendering",
    "clear_trajectory_visualization": "rendering",
    "plot_trajectory_in_scene": "rendering",
    "set_robot_models": "controllers",
    "initialize_planner_and_controller": "controllers",
    "add_joint_parameters": "controllers",
    "add_reset_button": "controllers",
    "set_joint_positions": "controllers",
    "get_joint_positions": "controllers",
    "get_joint_parameters": "controllers",
    "add_additional_parameters": "controllers",
    "update_simulation_parameters": "controllers",
    "save_joint_states": "controllers",
}
# Computed from the pre-split Simulation methods at commit 8883728 with the
# normalizer above (docstrings included; only ``_runtime.<name>`` reads unwrapped).
# Updated in 1.5.2: calls go to the selected PyBullet world, and commands are checked.
# Updated in 1.5.3: add_joint_parameters fits the slider ranges to the GUI, and
# get_joint_parameters undoes its float32 rounding.
AST_HASHES = {
    "set_robot_models": "8d38282263747804a56f4f3171c76e893c9f666f1ced5b6718e3f8eba2d7515d",
    "initialize_planner_and_controller": "f72c9e238ca1b0a36b7a99c88f5bf2719b0fca5dddfc5ee01494da345c084ae2",
    "add_joint_parameters": "1779b1d64931a44ee197dead9a8422ceb4857180ebab98a58205aaf918324d5d",
    "add_reset_button": "32beab2774ba107828b0ed1da99fe311b1fdc0396f42e3fcbda10e11728f64c9",
    "set_joint_positions": "1c1c4e5ca9c85a5651304c7f0b815177fc9a78324e3239714ebe440d98294a42",
    "get_joint_positions": "086eb5ca711ff747db664ff7019e7db7ab04d380d960cc3f5857d1413a483e0a",
    "_capsule_line": "abfe100843807c82e32d98b775f5adee64c744bbb4118c1e8098161a259e2174",
    "plot_trajectory": "0f2ecf33eac917bc7ce1b05153fd129687546b56a9f9f07b1b58304951d0228f",
    "_add_trajectory_markers": "af2637aa7b032165b7fed73e4a811d6f8ddc1107098164f1e0d8b708f82179aa",
    "clear_trajectory_visualization": "be2453b75f62cf58dc5310b189e972bd112296bf430a6c627172e576d6ef7de7",
    "get_joint_parameters": "62d8321182815630ff26a3e38b582877fea686675c8c68ee679bf754651f349c",
    "add_additional_parameters": "7899b68d368dda15984fc308d0f4202a0536a6c36de0ae741d53c73828811cb1",
    "update_simulation_parameters": "2c6eb6cafdaad932eaa19d7f90bfbc5f012761c3e4ab9e6be31dfcb6de1d2380",
    "save_joint_states": "9a73630f478c3119c52e9124c4a9ad43099be62f2a0a92e3a8517f76dedf50ae",
    "plot_trajectory_in_scene": "a9e658c9c129957ba600639238cafd9ed95b3a5f9f3d7669de26e85f1fe5eea7",
}


class _RuntimeNormalizer(ast.NodeTransformer):
    # Docstrings are intentionally NOT stripped: a pure relocation moves the
    # docstring verbatim too, so the hash must guard it. Only the historical
    # ``p``/``pybullet_data``/... reads rewritten to ``_runtime.<name>`` in the
    # moved methods are normalized back, so the hash matches the pre-split body.
    def visit_Attribute(self, node):
        node = self.generic_visit(node)
        if (
            isinstance(node.value, ast.Name)
            and node.value.id == "_runtime"
            and node.attr
            in {
                "p",
                "pybullet_data",
                "_PYBULLET_AVAILABLE",
                "_check_pybullet_available",
                "get_backend",
            }
        ):
            return ast.copy_location(ast.Name(id=node.attr, ctx=node.ctx), node)
        return node


def _stable_ast(node):
    if isinstance(node, ast.AST):
        fields = tuple(
            (name, _stable_ast(value))
            for name, value in ast.iter_fields(node)
            if name not in {"ctx", "type_comment", "type_params"}
        )
        return type(node).__name__, fields
    if isinstance(node, list):
        return tuple(_stable_ast(value) for value in node)
    return node


def _method_hash(descriptor):
    node = ast.parse(textwrap.dedent(inspect.getsource(descriptor))).body[0]
    node = _RuntimeNormalizer().visit(node)
    return hashlib.sha256(repr(_stable_ast(node)).encode()).hexdigest()


def _names(module):
    return frozenset(name for name in vars(module) if not name.startswith("__"))


def _concerns():
    rendering = importlib.import_module("ManipulaPy.sim.rendering")
    controllers = importlib.import_module("ManipulaPy.sim.controllers")
    return rendering, controllers


def test_sr10_concern_modules_exist():
    rendering, controllers = _concerns()
    assert _names(rendering) == RENDERING_NAMES
    assert _names(controllers) == CONTROLLERS_NAMES
    runtime = importlib.import_module("ManipulaPy.sim._runtime")
    assert _names(runtime) == RUNTIME_NAMES


def test_historical_module_package_and_class_surfaces_are_exact():
    cls = implementation.Simulation
    assert _names(package) == PACKAGE_NAMES
    assert _names(implementation) == IMPLEMENTATION_NAMES
    assert class_namespace(cls) == CLASS_NAMES
    assert cls.__bases__ == (object,)
    assert cls.__mro__ == (cls, object)
    assert cls.__name__ == "Simulation"
    assert cls.__module__ == "ManipulaPy.sim.simulation"
    for name in CLASS_NAMES - {"__dict__", "__doc__", "__module__", "__weakref__"}:
        assert isinstance(inspect.getattr_static(cls, name), types.FunctionType)


def test_raw_descriptors_and_signatures_are_installed_without_wrappers():
    rendering, controllers = _concerns()
    owners = {
        "rendering": rendering._RenderingConcern,
        "controllers": controllers._ControlConcern,
    }
    for name, owner_name in METHOD_OWNERS.items():
        public = inspect.getattr_static(implementation.Simulation, name)
        source = inspect.getattr_static(owners[owner_name], name)
        assert public is source
        assert type(public) is type(source)
        assert inspect.signature(getattr(implementation.Simulation, name)) == (
            inspect.signature(getattr(owners[owner_name], name))
        )


def test_all_moved_methods_match_pre_sr10_ast_hashes():
    actual = {
        name: _method_hash(inspect.getattr_static(implementation.Simulation, name))
        for name in AST_HASHES
    }
    assert actual == AST_HASHES


def test_public_identity_reexports_and_pickle_contracts_are_preserved():
    imported_package = importlib.import_module("ManipulaPy.sim")
    assert package.Simulation is implementation.Simulation
    assert imported_package.Simulation is implementation.Simulation
    assert implementation.Simulation.__module__ == "ManipulaPy.sim.simulation"
    for name in PACKAGE_NAMES - {"simulation"}:
        assert getattr(package, name) is getattr(implementation, name)

    instance = implementation.Simulation.__new__(implementation.Simulation)
    instance.marker = "sr10"
    restored = pickle.loads(pickle.dumps(instance))
    assert type(restored) is implementation.Simulation
    assert restored.marker == "sr10"


def test_runtime_rebinding_and_deletion_synchronize_both_views():
    runtime = importlib.import_module("ManipulaPy.sim._runtime")
    for name in (
        "p",
        "pybullet_data",
        "_PYBULLET_AVAILABLE",
        "_check_pybullet_available",
        "get_backend",
    ):
        original = getattr(implementation, name)
        sentinel = object()
        setattr(implementation, name, sentinel)
        assert implementation.__dict__[name] is sentinel
        assert runtime.__dict__[name] is sentinel
        assert getattr(implementation, name) is sentinel

        delattr(implementation, name)
        assert name not in implementation.__dict__
        assert name not in runtime.__dict__
        with pytest.raises(AttributeError):
            getattr(implementation, name)

        setattr(implementation, name, original)
        assert getattr(implementation, name) is original
        assert getattr(runtime, name) is original

    original_p = implementation.p
    patched_p = object()
    with mock.patch.object(implementation, "p", patched_p):
        assert implementation.p is patched_p
        assert runtime.p is patched_p
    assert implementation.p is original_p
    assert runtime.p is original_p


def test_runtime_rebinding_reaches_staying_and_moved_method_execution(monkeypatch):
    calls = []

    class FakePybullet:
        GUI = "GUI"
        DIRECT = "DIRECT"
        POSITION_CONTROL = "POSITION_CONTROL"

        def connect(self, mode):
            calls.append(("connect", mode))
            return 17

        def resetSimulation(self):
            calls.append(("reset",))

        def setAdditionalSearchPath(self, path):
            calls.append(("search", path))

        def setGravity(self, *gravity):
            calls.append(("gravity", gravity))

        def setTimeStep(self, time_step):
            calls.append(("time_step", time_step))

        def setJointMotorControlArray(self, *args, **kwargs):
            calls.append(("joint", args, kwargs))

    fake = FakePybullet()
    monkeypatch.setattr(implementation, "p", fake)
    monkeypatch.setattr(
        implementation,
        "pybullet_data",
        types.SimpleNamespace(getDataPath=lambda: "/fake/data"),
    )
    monkeypatch.setattr(implementation, "_PYBULLET_AVAILABLE", True)

    simulation = implementation.Simulation.__new__(implementation.Simulation)
    simulation.logger = types.SimpleNamespace(info=lambda *_args: None)
    simulation.physics_client = None
    simulation.time_step = 0.01
    simulation.robot_id = 3
    simulation.non_fixed_joints = [1]
    simulation.connect_simulation()
    simulation.set_joint_positions([0.25])
    assert calls == [
        ("connect", "GUI"),
        ("reset",),
        ("search", "/fake/data"),
        ("gravity", (0, 0, -9.81)),
        ("time_step", 0.01),
        (
            "joint",
            (3, [1], "POSITION_CONTROL"),
            {"targetPositions": [0.25], "forces": [1000.0]},
        ),
    ]
