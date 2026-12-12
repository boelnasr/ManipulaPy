# SPDX-License-Identifier: AGPL-3.0-or-later
"""Unit tests for the Colab TPU driver's pure helpers (no network, no JAX)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "run_tpu_contract_colab.py"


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
        "max_rel": 4e-7,
        "max_abs": 5e-9,
        "worst_rel_test": "b",
    }
    assert summary["near_singular"]["count"] == 1
    assert summary["near_singular"]["failed"] == 0
    assert summary["near_singular"]["worst_rel_test"] == "c"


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
    monkeypatch.setattr(driver, "PROBE_TIMEOUT_S", 0.5)
    monkeypatch.setattr(
        driver,
        "PROBE_SRC",
        "import sys, time\n"
        "if sys.argv[1] == 'hang':\n"
        "    time.sleep(30)\n"
        "print('PASS')\n",
    )
    driver._probe(tmp_path, {})
    out = capsys.readouterr().out
    assert "hang" in out and "TIMEOUT" in out
    assert "ok" in out and "PASS" in out
