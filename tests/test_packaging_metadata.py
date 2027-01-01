"""Regression tests for published optional-dependency metadata."""

from __future__ import annotations

import re
import tomllib
from pathlib import Path

PYPROJECT = Path(__file__).parents[1] / "pyproject.toml"


def _project_metadata() -> dict:
    with PYPROJECT.open("rb") as pyproject_file:
        return tomllib.load(pyproject_file)["project"]


def test_accelerators_remain_optional_and_only_jax_tpu_installs_tpu_jax() -> None:
    project = _project_metadata()
    dependencies = project["dependencies"]
    extras = project["optional-dependencies"]

    assert all(
        accelerator not in dependency.lower()
        for dependency in dependencies
        for accelerator in ("torch", "jax", "cupy")
    )
    assert extras["jax-tpu"] == [
        "jax[tpu]>=0.11.2; sys_platform == 'linux' and python_version >= '3.12'"
    ]
    assert all(
        "jax[tpu]" not in dependency.lower()
        for name, requirements in extras.items()
        if name != "jax-tpu"
        for dependency in requirements
    )
    # `all` stays CPU-only: TPU wheels are Linux-only and pin libtpu.
    assert any(dependency.startswith("jax[cpu]") for dependency in extras["all"])
    assert all(
        "jax[tpu]" not in dependency.lower() and "jax[cuda" not in dependency.lower()
        for dependency in extras["all"]
    )


def test_meshes_are_an_extra_of_their_own() -> None:
    """About 55 MB: only who asks for the meshes gets them."""
    extras = _project_metadata()["optional-dependencies"]

    assert extras["meshes"] == ["manipulapy-meshes>=1.0,<2"]
    assert all(
        "manipulapy-meshes" not in dependency.lower()
        for name, requirements in extras.items()
        if name != "meshes"
        for dependency in requirements
    )


# Oldest Python each JAX floor used in the extras supports (its requires-python).
# A new JAX floor must be recorded here before the test below accepts it.
_JAX_FLOOR_MIN_PYTHON = {"0.6.0": 10, "0.11.2": 12}


def test_every_jax_requirement_is_gated_off_unsupported_pythons() -> None:
    """No extra may become unresolvable on a supported Python.

    ``requires-python`` admits 3.11. JAX 0.6 declares ``>=3.10``, so
    ``jax>=0.6.0`` needs no marker, but JAX 0.11.2 declares ``>=3.12``. An
    unmarked requirement on a JAX floor newer than the project's own does not
    merely leave the backend unavailable there -- it makes
    ``pip install "ManipulaPy[...]"`` fail to resolve on an interpreter the
    project claims to support.
    """
    project = _project_metadata()
    assert project["requires-python"] == ">=3.11"

    jax_requirements = [
        dependency
        for requirements in project["optional-dependencies"].values()
        for dependency in requirements
        if dependency.lower().startswith("jax")
    ]
    assert jax_requirements, "expected JAX to appear in at least one extra"
    for dependency in jax_requirements:
        jax_floor = re.search(r">=\s*([\d.]+)", dependency).group(1)
        needs = _JAX_FLOOR_MIN_PYTHON[jax_floor]
        if needs > 11:
            match = re.search(r"python_version >= '3\.(\d+)'", dependency)
            assert match is not None and int(match.group(1)) >= needs, dependency


SETUP_PY = Path(__file__).parents[1] / "setup.py"


def _setup_py_literals() -> dict:
    """Literal keyword arguments of the setup() call in setup.py.

    Parsed with ast, so setup.py is never executed.
    """
    import ast

    tree = ast.parse(SETUP_PY.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and getattr(node.func, "id", None) == "setup":
            literals = {}
            for keyword in node.keywords:
                try:
                    literals[keyword.arg] = ast.literal_eval(keyword.value)
                except ValueError:
                    pass  # computed values such as find_packages(...)
            return literals
    raise AssertionError("setup() call not found in setup.py")


def test_legacy_setup_py_matches_pyproject() -> None:
    """setup.py is a legacy shim, but anything that still reads it must get
    the same metadata pyproject.toml publishes."""
    project = _project_metadata()
    setup = _setup_py_literals()

    assert setup["version"] == project["version"]
    assert setup["description"] == project["description"]
    assert setup["python_requires"] == project["requires-python"]
    assert setup["license"] == project["license"]
    assert setup["install_requires"] == project["dependencies"]
    assert setup["extras_require"] == project["optional-dependencies"]
    assert setup["keywords"] == project["keywords"]
    assert sorted(setup["classifiers"]) == sorted(project["classifiers"])
    assert setup["project_urls"] == project["urls"]


def test_package_carries_the_licences_of_the_robot_data() -> None:
    """The URDFs hold vendor data, so the vendors' licence texts ship with them."""
    root = PYPROJECT.parent
    project = _project_metadata()
    shipped = {p for pattern in project["license-files"] for p in root.glob(pattern)}
    data = root / "ManipulaPy" / "ManipulaPy_data"
    texts = {p for p in data.rglob("*") if p.name.startswith(("LICENSE", "NOTICE"))}
    assert root / "LICENSE.md" in shipped
    assert texts and texts <= shipped
    # setuptools stops building packages with licence classifiers or a licence table.
    assert isinstance(project["license"], str)
    assert not [c for c in project["classifiers"] if c.startswith("License ::")]


def test_requirements_txt_lists_every_runtime_dependency() -> None:
    """`pip install -r requirements.txt` must give a working core install:
    every runtime dependency in pyproject.toml is listed there (with or
    without the same bounds)."""

    def name(requirement: str) -> str:
        return re.split(r"[<>=!~;\[\s#]", requirement.strip(), maxsplit=1)[0].lower()

    requirements = Path(__file__).parents[1] / "requirements.txt"
    listed = {
        name(line)
        for line in requirements.read_text().splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    }
    missing = {name(dep) for dep in _project_metadata()["dependencies"]} - listed
    assert missing == set()
