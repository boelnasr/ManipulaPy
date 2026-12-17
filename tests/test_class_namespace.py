"""The class-namespace freeze ignores only what the interpreter adds."""

import sys

from tests._class_namespace import INTERPRETER_CLASS_ATTRIBUTES, class_namespace


def test_ignores_exactly_the_attributes_this_interpreter_adds():
    added_by_cpython_313 = {"__firstlineno__", "__static_attributes__"}
    expected = added_by_cpython_313 if sys.version_info >= (3, 13) else set()
    assert INTERPRETER_CLASS_ATTRIBUTES == expected


def test_namespace_is_what_the_class_body_defines():
    class Probe:
        """Probe."""

        def method(self):
            self.value = 1

    assert class_namespace(Probe) == {
        "__dict__",
        "__doc__",
        "__module__",
        "__weakref__",
        "method",
    }


def test_real_namespace_drift_is_still_reported():
    class Frozen:
        def method(self):
            pass

    class Added:
        def method(self):
            pass

        def extra(self):
            pass

    class Removed:
        pass

    class Renamed:
        def renamed(self):
            pass

    frozen = class_namespace(Frozen)
    for drifted in (Added, Removed, Renamed):
        assert class_namespace(drifted) != frozen, drifted.__name__
