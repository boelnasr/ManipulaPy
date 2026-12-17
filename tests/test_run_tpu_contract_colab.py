# SPDX-License-Identifier: AGPL-3.0-or-later
"""Unit tests for the Colab TPU driver's pure helpers (no network, no JAX)."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import shutil
import sys
from pathlib import Path

import pytest

_REPO = Path(__file__).resolve().parents[1]
_SCRIPT = _REPO / "scripts" / "run_tpu_contract_colab.py"


def _load():
    spec = importlib.util.spec_from_file_location("run_tpu_contract_colab", _SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


driver = _load()


def test_validate_sha_accepts_only_full_lowercase_hex():
    sha = "0123456789abcdef" * 2 + "01234567"
    assert driver.validate_sha(sha) == sha
    for bad in ("abc1234", sha.upper(), sha + "0"):
        with pytest.raises(ValueError):
            driver.validate_sha(bad)


def test_gradients_suite_deselects_the_cross_framework_tests():
    # `-k jax` alone also selects the torch-vs-JAX parity tests, which skip on
    # a TPU host without a working torch and so fail the no-skip check.
    assert driver.SUITES["gradients"] == [
        "tests/test_gradient_contract.py",
        "-k",
        "jax",
        "-m",
        "not cross_framework",
    ]


def test_collected_node_ids_reads_collect_only_output():
    out = "tests/a.py::t1\ntests/a.py::t2[x]\n\n2 tests collected in 0.10s\n"
    assert driver.collected_node_ids(out) == ["tests/a.py::t1", "tests/a.py::t2[x]"]


def test_summarize_tolerances_reports_the_worst_case():
    rows = [
        {"test": "a", "tier": "standard", "max_abs": 1e-9, "max_rel": 1e-8},
        {
            "test": "b",
            "tier": "standard",
            "max_abs": 5e-9,
            "max_rel": 4e-7,
            "passed": False,
        },
        {"test": "c", "tier": "near_singular", "max_abs": 1e-5, "max_rel": 2e-5},
    ]
    rows[0]["passed"] = rows[2]["passed"] = True
    summary = driver.summarize_tolerances(json.dumps(r) for r in rows)
    assert summary["standard"] == {
        "count": 2,
        "failed": 1,
        "unmeasured": 0,
        "max_rel": 4e-7,
        "max_abs": 5e-9,
        "passed_max_rel": 1e-8,  # Task 13 sets the tiers from passing rows only
        "passed_max_abs": 1e-9,
        "worst_rel_test": "b",
    }
    assert summary["near_singular"]["count"] == 1
    assert summary["near_singular"]["failed"] == 0
    assert summary["near_singular"]["worst_rel_test"] == "c"


def _unmeasured(test, tier):
    # assert_close logs null errors when the inputs cannot be compared.
    return {"test": test, "tier": tier, "max_abs": None, "max_rel": None}


def test_summarize_tolerances_counts_unmeasured_rows_outside_the_maxima():
    rows = [
        {**_unmeasured("a", "standard"), "passed": False},
        {"test": "b", "tier": "standard", "max_abs": 2e-9, "max_rel": 3e-8},
        {**_unmeasured("c", "log_grad"), "passed": False},
    ]
    rows[1]["passed"] = True
    summary = driver.summarize_tolerances(json.dumps(r) for r in rows)
    assert summary["standard"] == {
        "count": 2,
        "failed": 1,
        "unmeasured": 1,
        "max_rel": 3e-8,
        "max_abs": 2e-9,
        "passed_max_rel": 3e-8,
        "passed_max_abs": 2e-9,
        "worst_rel_test": "b",
    }
    assert summary["log_grad"] == {
        "count": 1,
        "failed": 1,
        "unmeasured": 1,
        "max_rel": 0.0,
        "max_abs": 0.0,
        "passed_max_rel": 0.0,
        "passed_max_abs": 0.0,
        "worst_rel_test": None,
    }


def test_print_tolerances_survives_an_unmeasured_row(tmp_path, capsys):
    log = tmp_path / "tpu-tolerances.jsonl"
    log.write_text(json.dumps({**_unmeasured("a", "standard"), "passed": False}))
    driver._print_tolerances(log)
    out = capsys.readouterr().out
    assert "standard       count=1 failed=1 unmeasured=1 max_rel=0.000e+00" in out


def test_print_tolerances_shows_the_passing_only_maxima(tmp_path, capsys):
    rows = [
        {"test": "a", "tier": "standard", "max_abs": 2e-9, "max_rel": 3e-8},
        {"test": "b", "tier": "standard", "max_abs": 5e-3, "max_rel": 6e-2},
    ]
    rows[0]["passed"], rows[1]["passed"] = True, False
    log = tmp_path / "tpu-tolerances.jsonl"
    log.write_text("".join(json.dumps(r) + "\n" for r in rows))
    driver._print_tolerances(log)
    assert (
        "  standard       count=2 failed=1 unmeasured=0 "
        "max_rel=6.000e-02 max_abs=5.000e-03 "
        "passed_max_rel=3.000e-08 passed_max_abs=2.000e-09 worst_rel_test=b"
    ) in capsys.readouterr().out.splitlines()


def test_main_rejects_a_bad_sha_without_network():
    assert driver.main(["abc"]) == 2


def test_main_refuses_to_delete_a_foreign_checkout(tmp_path, capsys):
    foreign = tmp_path / "ManipulaPy"
    foreign.mkdir()
    (foreign / "mine.txt").write_text("keep")
    assert driver.main(["a" * 40, "--workdir", str(tmp_path)]) == 2
    assert (foreign / "mine.txt").read_text() == "keep"
    assert "not a clone made by this driver" in capsys.readouterr().err


def test_prepare_clone_removes_a_previous_driver_clone(tmp_path):
    clone = tmp_path / "ManipulaPy"
    clone.mkdir()
    (clone / driver.CLONE_MARKER).write_text("x")
    assert driver._prepare_clone(clone) is True
    assert not clone.exists()


def test_probe_reports_timeout_for_a_hanging_case(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(driver, "PROBE_CASES", ["hang", "ok"])
    monkeypatch.setattr(driver, "PROBE_TIMEOUT_S", 3.0)
    monkeypatch.setattr(
        driver,
        "PROBE_SRC",
        "import sys, time\n"
        "if sys.argv[1] == 'hang':\n"
        "    print('diagnostic before the hang', flush=True)\n"
        "    time.sleep(30)\n"
        "print('PASS')\n",
    )
    driver._probe(tmp_path, {})
    out = capsys.readouterr().out
    assert "hang" in out and "TIMEOUT" in out
    assert "diagnostic before the hang" in out  # kept, not lost with the child
    assert "ok" in out and "PASS" in out


def test_probe_echoes_a_line_before_the_case_exits(tmp_path, monkeypatch):
    # The child waits for the parent to echo its first line; a runner that
    # buffers until exit never echoes it, so the child gives up and says so.
    seen = tmp_path / "seen"
    lines = []

    def fake_print(*args, **kwargs):
        lines.append(" ".join(map(str, args)))
        if "early" in lines[-1]:
            seen.touch()

    monkeypatch.setattr(driver, "print", fake_print, raising=False)
    monkeypatch.setattr(driver, "PROBE_CASES", ["wait"])
    monkeypatch.setattr(driver, "PROBE_TIMEOUT_S", 30.0)
    monkeypatch.setattr(
        driver,
        "PROBE_SRC",
        "import pathlib, time\n"
        "print('early', flush=True)\n"
        f"seen = pathlib.Path({str(seen)!r})\n"
        "deadline = time.monotonic() + 10\n"
        "while not seen.exists() and time.monotonic() < deadline:\n"
        "    time.sleep(0.02)\n"
        "print('ok streamed' if seen.exists() else 'FAIL parent saw nothing')\n",
    )
    driver._probe(tmp_path, {})
    assert lines[-1].split() == ["wait", "ok", "streamed"]


def test_probe_reports_an_exception_with_an_empty_message(
    tmp_path, monkeypatch, capsys
):
    # The real PROBE_SRC against a stand-in jax whose ops raise a bare
    # RuntimeError(), as some XLA errors do; so this needs no JAX install.
    stub = tmp_path / "stub" / "jax"
    stub.mkdir(parents=True)
    (stub / "__init__.py").write_text(
        "import types\n"
        "config = types.SimpleNamespace(update=lambda *args: None)\n"
        "lax = types.SimpleNamespace(Precision=types.SimpleNamespace(HIGHEST=None))\n"
        "block_until_ready = lambda x: x\n"
    )
    (stub / "numpy.py").write_text(
        "import types\n"
        "float32 = None\n"
        "linalg = types.SimpleNamespace(inv=None, cholesky=None, pinv=None)\n\n\n"
        "def asarray(*args, **kwargs):\n"
        "    raise RuntimeError()\n"
    )
    monkeypatch.setattr(driver, "PROBE_CASES", ["float32 matmul"])
    driver._probe(tmp_path, {"PYTHONPATH": str(stub.parent)})
    result = capsys.readouterr().out.strip().splitlines()[-1]
    assert result.split() == ["float32", "matmul", "FAIL", "RuntimeError:"]


def test_probe_returns_the_backend_cases_that_did_not_pass(
    tmp_path, monkeypatch, capsys
):
    # A JaxBackend case runs a production op, so it gates the result; a raw
    # JAX case only records what XLA:TPU supports.
    outcomes = ("ok", "fail", "error", "ok-exit-1", "crash", "hang")
    kinds = ("JaxBackend.op", "float32 op")
    real_timeout = driver.PROBE_TIMEOUT_S
    monkeypatch.setattr(
        driver,
        "PROBE_SRC",
        "import os, sys, time\n"
        "outcome = sys.argv[1].split()[-1]\n"
        "if outcome == 'crash':\n    os.abort()\n"
        "if outcome == 'hang':\n    time.sleep(30)\n"
        "if outcome == 'error':\n    sys.exit('ModuleNotFoundError: ManipulaPy')\n"
        "if outcome == 'ok-exit-1':\n"
        "    print('ok rel_err=1.00e-08', flush=True)\n    sys.exit(1)\n"
        "print('ok rel_err=1.00e-08' if outcome == 'ok' else 'FAIL RuntimeError: x')\n",
    )

    def run(outs, timeout):
        cases = [f"{kind} {o}" for kind in kinds for o in outs]
        monkeypatch.setattr(driver, "PROBE_CASES", cases)
        monkeypatch.setattr(driver, "PROBE_TIMEOUT_S", timeout)
        failed = driver._probe(tmp_path, {})
        lines = capsys.readouterr().out.splitlines()
        return failed, {
            line[:26].strip(): line[26:].strip()
            for line in lines
            if line.startswith(tuple(cases))
        }

    # Only the hang case needs a short limit. Aborting a child can take more
    # than 3 s on a loaded CI runner (it did on the Python 3.14 job), so the
    # other outcomes keep the driver's real timeout.
    failed, results = run(outcomes[:-1], real_timeout)
    hang_failed, hang_results = run(("hang",), 3.0)
    assert failed == [f"JaxBackend.op {o}" for o in outcomes[1:-1]]
    assert hang_failed == ["JaxBackend.op hang"]
    results.update(hang_results)
    for kind in kinds:  # both kinds still print
        assert results[f"{kind} ok"] == "ok rel_err=1.00e-08"
        assert results[f"{kind} fail"] == "FAIL RuntimeError: x"
        assert results[f"{kind} error"] == "ModuleNotFoundError: ManipulaPy"
        assert results[f"{kind} ok-exit-1"] == "FAIL rc=1 after: ok rel_err=1.00e-08"
        assert results[f"{kind} crash"] == "CRASH signal 6"
        assert results[f"{kind} hang"] == "TIMEOUT after 3s"


_SVD_CASES = ["float32 svd(full)", "float64 svd(full)", "JaxBackend.svd float32"]


def test_probe_runs_the_full_svd_cases_on_cpu_jax(monkeypatch, capsys):
    # The full SVD with U and V is the nearest relative of the float32 pinv
    # that crashed XLA:TPU, so the probe must cover it in float32.
    assert set(_SVD_CASES) <= set(driver.PROBE_CASES)
    if importlib.util.find_spec("jax") is None:
        pytest.skip("JAX is not installed")
    monkeypatch.setattr(driver, "PROBE_CASES", _SVD_CASES)
    driver._probe(_REPO, {"JAX_PLATFORMS": "cpu"})
    lines = capsys.readouterr().out.splitlines()
    for case in _SVD_CASES:
        (result,) = [line[len(case) :].split() for line in lines if case in line]
        assert result[0] == "ok", (case, result)
        assert float(result[1].removeprefix("rel_err=")) < 1e-5, (case, result)


class _FakeChildren:
    """Stands in for ``driver._stream``: answers each child command by its shape."""

    def __init__(
        self,
        nodes=("tests/t.py::a", "tests/t.py::b"),
        *,
        collect_rc=0,
        pytest_rc=0,
        junit=True,
        check_rc=0,
        node_rc=None,
    ):
        self.nodes = list(nodes)
        self.collect_rc = collect_rc
        self.pytest_rc = pytest_rc
        self.junit = junit
        self.check_rc = check_rc
        self.node_rc = node_rc or {}
        self.calls = []

    def __call__(self, cmd, cwd=None, env=None, timeout=None):
        cmd = [str(part) for part in cmd]
        self.calls.append((cmd, cwd, env))
        # A child resolves relative paths against its own working directory.
        here = Path(cwd) if cwd is not None else Path.cwd()
        if "--collect-only" in cmd:
            listing = "".join(f"{node}\n" for node in self.nodes)
            return self.collect_rc, f"{listing}\n{len(self.nodes)} tests collected\n"
        if cmd[1].endswith("assert_junit_no_skips.py"):
            # python exits 2 when it cannot open the script.
            return (self.check_rc if (here / cmd[1]).is_file() else 2), ""
        junit = [
            part.split("=", 1)[1] for part in cmd if part.startswith("--junitxml=")
        ]
        if junit:
            if self.junit:
                xml = here / junit[0]
                xml.parent.mkdir(parents=True, exist_ok=True)
                xml.write_text("<testsuites/>")
            return self.pytest_rc, ""
        if cmd[1:3] == ["-m", "pytest"]:
            return self.node_rc.get(cmd[3], 0), ""
        return 0, ""  # pip install, import jax, version banner

    def suite_runs(self):
        return [cmd for cmd, _, _ in self.calls if "--junitxml=" in " ".join(cmd)]

    def checks(self):
        return [cmd for cmd, _, _ in self.calls if cmd[1].endswith("no_skips.py")]


@pytest.fixture
def clone(tmp_path):
    script = tmp_path / "scripts" / "assert_junit_no_skips.py"
    script.parent.mkdir()
    script.write_text("")
    return tmp_path


def _write_probe_tests(root):
    shutil.copy(_REPO / "pyproject.toml", root)
    (root / "tests").mkdir()
    (root / "tests" / "test_probe.py").write_text(
        "import pytest\n\n\n"
        "def test_one():\n    pass\n\n\n"
        "@pytest.mark.parametrize('x', [1, 2])\n"
        "def test_two(x):\n    pass\n"
    )


def test_collect_lists_node_ids_under_the_repo_addopts(tmp_path):
    # Real pytest under the repo's own [tool.pytest.ini_options], whose -v
    # cancels a bare -q and used to print a <Function> tree with no node ids.
    _write_probe_tests(tmp_path)
    rc, nodes = driver._collect(
        tmp_path, ["tests/test_probe.py"], {"PYTEST_ADDOPTS": ""}
    )
    assert rc == 0
    assert nodes == [
        "tests/test_probe.py::test_one",
        "tests/test_probe.py::test_two[1]",
        "tests/test_probe.py::test_two[2]",
    ]


@pytest.mark.parametrize(
    "inherited", ["--deselect tests/test_probe.py::test_one", "-k two"]
)
def test_collect_ignores_an_inherited_pytest_addopts(tmp_path, monkeypatch, inherited):
    # An inherited selection shrinks the collected baseline and the run alike,
    # so the count check could not see the test it removed.
    _write_probe_tests(tmp_path)
    monkeypatch.setenv("PYTEST_ADDOPTS", inherited)
    rc, nodes = driver._collect(tmp_path, ["tests/test_probe.py"], {})
    assert rc == 0
    assert len(nodes) == 3


def test_run_suite_clears_pytest_addopts_for_every_pytest_child(clone, monkeypatch):
    # _stream lays env over os.environ, so an empty value replaces any
    # inherited one: in the collection, the suite run and each node rerun.
    fake = _FakeChildren(pytest_rc=-11, junit=False)
    monkeypatch.setattr(driver, "_stream", fake)
    assert driver._run_suite("contract", clone, {"JAX_PLATFORMS": "tpu"}) is False
    envs = [env for cmd, _, env in fake.calls if cmd[1:3] == ["-m", "pytest"]]
    # The collection, the suite run and the two node reruns.
    assert envs == [{"JAX_PLATFORMS": "tpu", "PYTEST_ADDOPTS": ""}] * 4


@pytest.mark.parametrize(
    "collect_rc, nodes", [(2, []), (4, ["tests/t.py::a"]), (0, [])]
)
def test_run_suite_fails_on_an_unsuccessful_collection(
    clone, monkeypatch, capsys, collect_rc, nodes
):
    fake = _FakeChildren(nodes, collect_rc=collect_rc)
    monkeypatch.setattr(driver, "_stream", fake)
    assert driver._run_suite("contract", clone, {}) is False
    assert f"suite contract: collection failed (rc={collect_rc}" in (
        capsys.readouterr().out
    )
    assert fake.suite_runs() == []


_SHA = "a" * 40


@pytest.fixture
def fake_main(monkeypatch):
    """Fake every child of ``main``: git, pip, the suites and the probe."""
    fake = _FakeChildren()

    def fake_git(*args, cwd=None):
        if args[0] == "clone":
            # git resolves the target against the parent's cwd (cwd=None).
            script = Path(args[-1]) / "scripts" / "assert_junit_no_skips.py"
            script.parent.mkdir(parents=True)
            script.write_text("")
        return 0, (_SHA + "\n" if args[0] == "rev-parse" else "")

    monkeypatch.setattr(driver, "_git", fake_git)
    monkeypatch.setattr(driver, "_stream", fake)
    monkeypatch.setattr(driver, "_probe", lambda clone, env: [])
    return fake


def test_main_passes_with_a_relative_workdir(fake_main, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert driver.main([_SHA, "--workdir", "runs", "--suite", "contract"]) == 0
    clone = (tmp_path / "runs" / "ManipulaPy").resolve()
    assert (clone / "tpu-contract.xml").is_file()
    logs = {env["MANIPULAPY_TOLERANCE_LOG"] for _, _, env in fake_main.calls if env}
    assert logs == {str(clone / "tpu-tolerances.jsonl")}


def test_main_names_every_suite_behind_a_full_pass(fake_main, tmp_path, capsys):
    assert driver.main([_SHA, "--workdir", str(tmp_path)]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines[-1] == "RESULT: PASS (contract, freeze, callsites, gradients)"
    tested = lines.index(f"Tested commit: {_SHA}")
    assert lines[tested + 1].startswith("Driver: ")


def test_main_marks_a_subset_pass_as_partial(fake_main, tmp_path, capsys):
    argv = [_SHA, "--workdir", str(tmp_path), "--suite", "callsites"]
    assert driver.main(argv) == 0
    out = capsys.readouterr().out
    assert "RESULT: PASS" not in out
    assert out.splitlines()[-1] == (
        "RESULT: PARTIAL (passed: callsites; not run: contract, freeze, gradients)"
    )


@pytest.mark.parametrize(
    ("suites", "pytest_rc", "result"),
    [
        ([], 0, "RESULT: FAIL (probe JaxBackend.svd float32)"),
        (["--suite", "callsites"], 0, "RESULT: FAIL (probe JaxBackend.svd float32)"),
        (
            ["--suite", "contract"],
            1,
            "RESULT: FAIL (contract, probe JaxBackend.svd float32)",
        ),
    ],
    ids=["full", "subset", "with-a-failed-suite"],
)
def test_main_fails_on_a_failed_backend_probe_case(
    fake_main, tmp_path, monkeypatch, capsys, suites, pytest_rc, result
):
    fake_main.pytest_rc = pytest_rc
    failed = ["JaxBackend.svd float32"]
    monkeypatch.setattr(driver, "_probe", lambda clone, env: failed)
    assert driver.main([_SHA, "--workdir", str(tmp_path), *suites]) == 1
    assert capsys.readouterr().out.splitlines()[-1] == result


@pytest.mark.parametrize(
    ("copy", "verdict"),
    [
        (None, "Driver: cannot compare with "),
        (b"# another driver\n", "Driver: DIFFERS from "),
        (_SCRIPT.read_bytes(), "Driver: identical to "),
    ],
    ids=["missing", "differs", "identical"],
)
def test_driver_copy_line_compares_with_the_tested_commit(tmp_path, copy, verdict):
    tested = tmp_path / "scripts" / "run_tpu_contract_colab.py"
    if copy is not None:
        tested.parent.mkdir()
        tested.write_bytes(copy)
    assert driver._driver_copy_line(tmp_path).startswith(f"{verdict}{tested}")


def _tested_driver(clone, data=b"# driver at the tested commit\n"):
    tested = clone / "scripts" / "run_tpu_contract_colab.py"
    tested.parent.mkdir()
    tested.write_bytes(data)
    return tested


def test_driver_copy_line_names_file_as_the_running_copy(tmp_path):
    tested = _tested_driver(tmp_path, _SCRIPT.read_bytes())
    assert driver._driver_copy_line(tmp_path) == (
        f"Driver: identical to {tested} (running copy {_SCRIPT}, from __file__)"
    )


@pytest.mark.parametrize("file_state", ["undefined", "unreadable"])
@pytest.mark.parametrize(
    ("running", "verdict"),
    [
        (b"# driver at the tested commit\n", "identical to"),
        (b"# local\n", "DIFFERS from"),
    ],
    ids=["identical", "differs"],
)
def test_driver_copy_line_falls_back_to_argv0(
    tmp_path, monkeypatch, file_state, running, verdict
):
    # `colab run` executes the source without defining __file__.
    if file_state == "undefined":
        monkeypatch.delattr(driver, "__file__")
    else:
        monkeypatch.setattr(driver, "__file__", str(tmp_path / "gone.py"))
    uploaded = tmp_path / "uploaded.py"
    uploaded.write_bytes(running)
    monkeypatch.setattr(sys, "argv", [str(uploaded), _SHA])
    tested = _tested_driver(tmp_path)
    assert driver._driver_copy_line(tmp_path) == (
        f"Driver: {verdict} {tested} (running copy {uploaded}, from sys.argv[0])"
    )


@pytest.mark.parametrize(
    "argv", [[], [""], ["-c", _SHA], ["missing.py", _SHA], ["scripts", _SHA]]
)
def test_driver_copy_line_prints_the_tested_sha256_without_a_running_file(
    tmp_path, monkeypatch, argv
):
    monkeypatch.delattr(driver, "__file__")
    monkeypatch.chdir(tmp_path)  # "scripts" is then a directory, not a file
    monkeypatch.setattr(sys, "argv", argv)
    data = b"# driver at the tested commit\n"
    tested = _tested_driver(tmp_path, data)
    assert driver._driver_copy_line(tmp_path) == (
        f"Driver: running copy not found; sha256 of {tested} is "
        f"{hashlib.sha256(data).hexdigest()}, compare it with a local "
        "`sha256sum scripts/run_tpu_contract_colab.py`"
    )


def test_main_help_exits_zero(capsys):
    assert driver.main(["--help"]) == 0
    assert "usage:" in capsys.readouterr().out


def test_main_runs_a_repeated_suite_once_in_the_given_order(fake_main, tmp_path):
    argv = [_SHA, "--workdir", str(tmp_path)]
    argv += ["--suite", "freeze", "--suite", "contract", "--suite", "freeze"]
    assert driver.main(argv) == 0
    xmls = [Path(cmd[-1].split("=", 1)[1]).name for cmd in fake_main.suite_runs()]
    assert xmls == ["tpu-freeze.xml", "tpu-contract.xml"]


def test_run_suite_passes_a_clean_run(clone, monkeypatch):
    fake = _FakeChildren()
    monkeypatch.setattr(driver, "_stream", fake)
    assert driver._run_suite("contract", clone, {}) is True
    (check,) = fake.checks()
    assert check[-3:] == [str(clone / "tpu-contract.xml"), "--expected-tests", "2"]


@pytest.mark.parametrize("rc", [-11, 134])
def test_run_suite_reruns_each_node_after_a_crash(clone, monkeypatch, capsys, rc):
    nodes = ["tests/t.py::a", "tests/t.py::b", "tests/t.py::c", "tests/t.py::d"]
    rerun_rc = {nodes[1]: 1, nodes[2]: -6, nodes[3]: 134}
    fake = _FakeChildren(nodes, pytest_rc=rc, junit=False, node_rc=rerun_rc)
    monkeypatch.setattr(driver, "_stream", fake)
    assert driver._run_suite("contract", clone, {}) is False
    out = capsys.readouterr().out
    assert f"suite contract: pytest rc={rc}, re-running each node alone" in out
    assert "NODE tests/t.py::a -> passed" in out
    assert "NODE tests/t.py::b -> failed" in out
    assert "NODE tests/t.py::c -> crashed(-6)" in out
    assert "NODE tests/t.py::d -> crashed(134)" in out
    assert fake.checks() == []


def test_run_suite_fails_and_reruns_when_the_junit_file_is_missing(
    clone, monkeypatch, capsys
):
    fake = _FakeChildren(pytest_rc=0, junit=False)
    monkeypatch.setattr(driver, "_stream", fake)
    assert driver._run_suite("contract", clone, {}) is False
    out = capsys.readouterr().out
    assert "NODE tests/t.py::a -> passed" in out
    assert "NODE tests/t.py::b -> passed" in out


@pytest.mark.parametrize(
    "outcome", [{"check_rc": 1}, {"pytest_rc": 1}], ids=["junit-check", "pytest"]
)
def test_run_suite_fails_when_the_junit_check_or_pytest_fails(
    clone, monkeypatch, outcome
):
    fake = _FakeChildren(**outcome)
    monkeypatch.setattr(driver, "_stream", fake)
    assert driver._run_suite("contract", clone, {}) is False
    assert len(fake.checks()) == 1  # the check still runs for the evidence
