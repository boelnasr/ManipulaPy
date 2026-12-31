"""Static checks on the ``hosted-pybullet`` job of ``test.yml``.

The other hosted jobs have no PyBullet or trimesh and deselect the
``simulation`` and ``vision`` markers, so this job is the only hosted place
where those tests run. A skip for a missing dependency would leave it green
while testing nothing, so the gate script is executed against sample reports.
"""

import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
JOB = "hosted-pybullet"
LOCK = ".github/requirements/test-simulation.txt"
GATE_STEP = "Refuse a run where a dependency was missing"


def _job() -> dict:
    workflow = yaml.safe_load(
        (ROOT / ".github" / "workflows" / "test.yml").read_text(encoding="utf-8")
    )
    return workflow["jobs"][JOB]


def _step(name: str) -> dict:
    matches = [s for s in _job()["steps"] if s.get("name") == name]
    assert len(matches) == 1, f"expected one step named {name!r}"
    return matches[0]


def _grouped_files() -> list:
    return [
        path
        for group in _job()["strategy"]["matrix"]["include"]
        for path in group["files"].split()
    ]


def test_job_is_hosted_and_has_no_switch() -> None:
    job = _job()
    assert job["runs-on"] == "ubuntu-latest"
    assert "if" not in job
    assert "permissions" not in job  # inherits the read-only default
    assert job["timeout-minutes"] <= 30
    assert 2 <= len(job["strategy"]["matrix"]["include"]) <= 3


def test_install_is_hash_locked_and_has_no_gpu_stack() -> None:
    runs = "\n".join(step.get("run", "") for step in _job()["steps"])
    assert f"--require-hashes -r {LOCK}" in runs
    assert "--no-deps --no-build-isolation -e ." in runs
    lock = (ROOT / LOCK).read_text(encoding="utf-8")
    pinned = {line.split("==")[0] for line in lock.splitlines() if "==" in line}
    assert {"pybullet", "trimesh", "opencv-python-headless", "scikit-learn"} <= pinned
    assert not {p for p in pinned if p == "torch" or p.startswith("nvidia-")}


def test_groups_cover_the_pybullet_and_trimesh_suites_once() -> None:
    files = _grouped_files()
    assert len(files) == len(set(files))
    assert all((ROOT / path).is_file() for path in files)
    needed = {
        f"tests/{path.name}"
        for path in (ROOT / "tests").glob("test_*.py")
        if path.name != Path(__file__).name
        and any(
            word in path.read_text(encoding="utf-8")
            for word in (
                "import pybullet",
                'importorskip("pybullet")',
                "real pybullet",
                "trimesh",
            )
        )
    }
    assert needed <= set(files), sorted(needed - set(files))


@pytest.mark.parametrize(
    "message, passes",
    [
        ("could not import 'pybullet': No module named 'pybullet'", False),
        ("Simulation dependencies not available or skipped", False),
        ("PyBullet is not installed", False),
        ("needs the real pybullet", False),
        ("requires real pybullet", False),
        ("PyBullet not connected: Not connected to physics server.", True),
    ],
)
def test_gate_fails_only_on_dependency_skips(tmp_path, message, passes) -> None:
    script = _step(GATE_STEP)["run"].split("<<'PY'\n")[1].rsplit("PY", 1)[0]
    (tmp_path / "hosted-pybullet.xml").write_text(
        '<testsuites><testsuite><testcase classname="c" name="n">'
        f'<skipped message="{message}"/></testcase></testsuite></testsuites>',
        encoding="utf-8",
    )
    done = subprocess.run(
        [sys.executable, "-c", script], cwd=tmp_path, capture_output=True, text=True
    )
    assert (done.returncode == 0) is passes, done.stdout + done.stderr


def test_ci_variable_does_not_disable_the_installed_pybullet() -> None:
    """GitHub sets ``CI=true``; conftest must still run the simulation tests."""
    done = subprocess.run(
        [
            sys.executable,
            "-c",
            "import conftest as c; "
            "print(c.PYBULLET_AVAILABLE, c.SKIP_SIMULATION_TESTS, "
            "c.test_module_availability('pybullet'))",
        ],
        cwd=ROOT / "tests",
        env={**os.environ, "CI": "true", "SKIP_SIMULATION_TESTS": "false"},
        capture_output=True,
        text=True,
        check=True,
    )
    available, skipped, real = done.stdout.split()[-3:]
    assert available == real
    assert skipped == "False"
