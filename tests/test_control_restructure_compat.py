"""Compatibility and pure-move guards for the SR8 control split."""

import ast
import hashlib
import importlib
import inspect
import pickle
import textwrap

import pytest

import ManipulaPy.control as control
import ManipulaPy.control.manipulator_controller as implementation
from tests._class_namespace import class_namespace

PACKAGE_NAMES = frozenset("""
    Any Dict List ManipulatorController MPCController MPCResult mpc NDArray Optional Tuple Union
    _as_backend_array _to_host_array _validate_i_clamp annotations get_backend
    logger logging manipulator_controller np plt
    """.split())
IMPLEMENTATION_NAMES = frozenset("""
    Any BackendArray Dict List ManipulatorController NDArray Optional _StateOwner
    Tuple Union _as_backend_array _to_host_array _validate_i_clamp annotations
    dataclass get_backend logger logging np plt use_backend
    """.split())
METHOD_OWNERS = {
    "computed_torque_control": "computed_torque",
    "feedforward_control": "computed_torque",
    "pd_feedforward_control": "computed_torque",
    "enforce_limits": "computed_torque",
    "joint_space_control": "computed_torque",
    "cartesian_space_control": "computed_torque",
    "pd_control": "pid",
    "pid_control": "pid",
    "robust_control": "robust_adaptive",
    "adaptive_control": "robust_adaptive",
    "kalman_filter_predict": "kalman",
    "kalman_filter_update": "kalman",
    "kalman_filter_control": "kalman",
    "plot_steady_state_response": "metrics",
    "calculate_rise_time": "metrics",
    "calculate_percent_overshoot": "metrics",
    "calculate_settling_time": "metrics",
    "calculate_steady_state_error": "metrics",
    "ziegler_nichols_tuning": "metrics",
    "tune_controller": "metrics",
    "find_ultimate_gain_and_period": "metrics",
}
CLASS_NAMES = frozenset(
    {
        "__dict__",
        "__doc__",
        "__init__",
        "__module__",
        "__weakref__",
        "_normalize_state",
        "_set_state",
        *METHOD_OWNERS,
    }
)
# Refresh only the laws changed for gain handling, integral state,
# adaptation, Kalman propagation, signed step metrics and tuning.
AST_HASHES = {
    "computed_torque_control": "5f0f39ffeb0ec349815275c81ab7742bf9628b459eeeb01e6fcffa85a9f2f987",  # noqa: E501
    "pd_control": "1bf20610b2d7ede3eb1518b69537e65ea17fe92ecc57daac4119d59c9081c5e9",
    "pid_control": "053a70396e55c36ca000ce6c1c05ce3f89de91dc109253e6e94dfa9824473a5b",
    "robust_control": "61633ce9981f5ab3f18d8771dfdac79b3f2f7fff3505f14b40b9c83279b2e171",  # noqa: E501
    "adaptive_control": "9c7881aa13cbda7d0ceaa5d25b887c901f19a8caa7c4df3e23ddbf4c97f5aec4",  # noqa: E501
    "kalman_filter_predict": "6c88b2987078525b3040475f97179ca6e9af9bd00e09cf0eba8a623cb2c6d444",  # noqa: E501
    "kalman_filter_update": "7da262e622a77978cfc72145e129bd644517dbda26eba78b9df1057021184ffd",  # noqa: E501
    "kalman_filter_control": "90d5e71315c2e9084a62a4b5f219411f5ea2825bac896a12fc5cf3889e3dac96",  # noqa: E501
    "feedforward_control": "dedafb51e923949518f103009961f8b459d0b475cdef9863b83af285d221338f",  # noqa: E501
    "pd_feedforward_control": "d0a1d119b6f4a87c363da33e289062d8f00216f639b20eb8174e73fff2269813",  # noqa: E501
    # Intentional command validation and optional per-joint velocity limits.
    "enforce_limits": "2d8672b4ca86922da97d22126270d5bf015fd4c07a463d7204afbeae29b3364c",  # noqa: E501
    "plot_steady_state_response": "a99d5caca42acc358047fab452e9b7d6f9681da4cef06d7515e8cf1388088507",  # noqa: E501
    "calculate_rise_time": "04ef67b84f190d15b4f5419d04db40b1baf477e494ee9f6f9b8d82659dc7c8dd",  # noqa: E501
    "calculate_percent_overshoot": "b4d63d9354fc0181366bb5c392e6a8140d248e8cc8095c1884884ef47760c6b5",  # noqa: E501
    "calculate_settling_time": "e20e958ef7dd6a1fe003092c3561e8b1112d955662003e25410aba19984c5164",  # noqa: E501
    "calculate_steady_state_error": "aa5f1c304c35f850f2d595eb1ea6eb4d5a143ab6d50a0296ff1e0bbfc7c2e3cf",  # noqa: E501
    "joint_space_control": "9bbff900040345d232386b85204b0b460f96df45d2985e4e5131ea0602b52d1f",  # noqa: E501
    "cartesian_space_control": "8b3fdd7ec2e637e8810a1968fecd8a621e4c0c005b896a2b07ee75ace7585c7e",  # noqa: E501
    "ziegler_nichols_tuning": "c2130a3136fda927be64bc2822d4bb7c42263b703a5751873a9babdca6ad132a",  # noqa: E501
    "tune_controller": "517a36c4bb55bc37a4ba8cfbe174c7665673797c9483b95d1d9a2bb893f065e3",  # noqa: E501
    "find_ultimate_gain_and_period": "e7e5b75e55473dc40938943d9419e858636d9c7f36d6c104ef002d5ad32537be",  # noqa: E501
}


class _RuntimeNormalizer(ast.NodeTransformer):
    def visit_FunctionDef(self, node):
        node = self.generic_visit(node)
        if (
            node.body
            and isinstance(node.body[0], ast.Expr)
            and isinstance(node.body[0].value, ast.Constant)
            and isinstance(node.body[0].value.value, str)
        ):
            node.body.pop(0)
        return node

    def visit_Attribute(self, node):
        node = self.generic_visit(node)
        if isinstance(node.value, ast.Name) and node.value.id == "_runtime":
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
    function = (
        descriptor.__func__ if isinstance(descriptor, staticmethod) else descriptor
    )
    node = ast.parse(textwrap.dedent(inspect.getsource(function))).body[0]
    node = _RuntimeNormalizer().visit(node)
    return hashlib.sha256(repr(_stable_ast(node)).encode()).hexdigest()


def _names(module):
    return frozenset(name for name in vars(module) if not name.startswith("__"))


def test_sr8_concern_modules_exist():
    for name in ("computed_torque", "pid", "robust_adaptive", "kalman", "metrics"):
        importlib.import_module(f"ManipulaPy.control.{name}")


def test_historical_module_package_and_class_surfaces_are_exact():
    cls = implementation.ManipulatorController
    assert _names(control) == PACKAGE_NAMES
    assert _names(implementation) == IMPLEMENTATION_NAMES
    assert class_namespace(cls) == CLASS_NAMES
    assert cls.__bases__ == (object,)
    assert cls.__mro__ == (cls, object)


def test_raw_descriptors_and_signatures_are_installed_without_wrappers():
    cls = implementation.ManipulatorController
    for name, module_name in METHOD_OWNERS.items():
        module = importlib.import_module(f"ManipulaPy.control.{module_name}")
        owner = next(
            value
            for key, value in vars(module).items()
            if key.endswith("Concern") and inspect.isclass(value)
        )
        public = inspect.getattr_static(cls, name)
        source = inspect.getattr_static(owner, name)
        assert public is source
        assert type(public) is type(source)
        assert inspect.signature(getattr(cls, name)) == inspect.signature(
            getattr(owner, name)
        )
    assert isinstance(inspect.getattr_static(cls, "enforce_limits"), staticmethod)


def test_all_moved_methods_match_pre_sr8_ast_hashes():
    actual = {
        name: _method_hash(
            inspect.getattr_static(implementation.ManipulatorController, name)
        )
        for name in AST_HASHES
    }
    assert actual == AST_HASHES


def test_public_identity_and_pickle_contracts_are_preserved():
    assert control.ManipulatorController is implementation.ManipulatorController
    instance = implementation.ManipulatorController.__new__(
        implementation.ManipulatorController
    )
    instance.marker = "sr8"
    restored = pickle.loads(pickle.dumps(instance))
    assert type(restored) is implementation.ManipulatorController
    assert restored.marker == "sr8"


def test_package_runtime_rebinding_and_delete_reach_moved_method(monkeypatch):
    original = control._as_backend_array
    calls = []

    def patched(value):
        calls.append(value)
        return original(value)

    monkeypatch.setattr(control, "_as_backend_array", patched)
    controller = implementation.ManipulatorController.__new__(
        implementation.ManipulatorController
    )
    result = controller.pd_control(1.0, 0.0, 0.0, 0.0, 1.0, 0.0)
    assert float(result) == 1.0
    assert len(calls) == 6

    monkeypatch.delattr(control, "_as_backend_array")
    with pytest.raises((AttributeError, NameError)):
        controller.pd_control(1.0, 0.0, 0.0, 0.0, 1.0, 0.0)
