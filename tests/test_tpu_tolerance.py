# SPDX-License-Identifier: AGPL-3.0-or-later
"""Tests for the per-platform TPU tolerance helper."""

import json
import sys
import types

import numpy as np
import pytest

import tests._tpu_tolerance as tt


def test_tolerance_is_unchanged_off_tpu(monkeypatch):
    monkeypatch.setattr(tt, "on_tpu", lambda: False)
    assert tt.tolerance("standard", rtol=1e-12, atol=1e-12) == {
        "rtol": 1e-12,
        "atol": 1e-12,
    }
    assert tt.tolerance("near_singular", rtol=0.0, atol=1e-9) == {
        "rtol": 0.0,
        "atol": 1e-9,
    }


def test_tolerance_uses_the_tier_on_tpu_but_never_tightens(monkeypatch):
    monkeypatch.setattr(tt, "on_tpu", lambda: True)
    assert tt.tolerance("standard", rtol=1e-12, atol=1e-12) == {
        "rtol": 1e-6,
        "atol": 1e-7,
    }
    assert tt.tolerance("standard", rtol=1e-5, atol=1e-6) == {
        "rtol": 1e-5,
        "atol": 1e-6,
    }


def test_unknown_tier_is_rejected():
    with pytest.raises(ValueError, match="unknown tolerance tier"):
        tt.tolerance("loose", rtol=1e-6, atol=0.0)


@pytest.mark.parametrize(
    ("angle", "tier"),
    [
        (0.0, "near_singular"),
        (1e-4, "near_singular"),
        (2e-4, "log_grad"),
        (np.pi - 1e-3, "near_singular"),
        (np.pi - 2e-3, "log_grad"),
        (-np.pi, "near_singular"),
    ],
)
def test_log_tier_follows_the_documented_boundaries(angle, tier):
    assert tt.log_tier(angle) == tier


def test_cond_tier_boundary():
    assert tt.cond_tier(1e4) == "near_singular"
    assert tt.cond_tier(9.9e3) == "standard"


def test_assert_close_records_the_measured_error(tmp_path, monkeypatch):
    log = tmp_path / "tol.jsonl"
    monkeypatch.setenv("MANIPULAPY_TOLERANCE_LOG", str(log))
    tt.assert_close([1.0, 2.0], [1.0, 2.0 + 2e-9], tier="standard", rtol=1e-8)
    entry = json.loads(log.read_text().splitlines()[-1])
    assert entry["tier"] == "standard" and entry["passed"] is True
    assert entry["max_abs"] == pytest.approx(2e-9, rel=1e-3)
    assert entry["max_rel"] == pytest.approx(1e-9, rel=1e-3)
    assert "test_assert_close_records_the_measured_error" in entry["test"]


def test_assert_close_records_then_raises_on_failure(tmp_path, monkeypatch):
    log = tmp_path / "tol.jsonl"
    monkeypatch.setenv("MANIPULAPY_TOLERANCE_LOG", str(log))
    with pytest.raises(AssertionError):
        tt.assert_close([1.0], [1.1], tier="standard", rtol=1e-6)
    assert json.loads(log.read_text().splitlines()[-1])["passed"] is False


def _last_entry(log):
    return json.loads(log.read_text().splitlines()[-1])


def test_assert_close_logging_accepts_bool_inputs(tmp_path, monkeypatch):
    log = tmp_path / "tol.jsonl"
    monkeypatch.setenv("MANIPULAPY_TOLERANCE_LOG", str(log))
    tt.assert_close([True], [True], tier="standard")
    entry = _last_entry(log)
    assert entry["passed"] is True and entry["max_abs"] == 0.0


def test_assert_close_logging_does_not_wrap_unsigned_ints(tmp_path, monkeypatch):
    log = tmp_path / "tol.jsonl"
    monkeypatch.setenv("MANIPULAPY_TOLERANCE_LOG", str(log))
    actual = np.array([0], dtype=np.uint8)
    desired = np.array([255], dtype=np.uint8)
    with pytest.raises(AssertionError):
        tt.assert_close(actual, desired, tier="standard")
    entry = _last_entry(log)
    assert entry["max_abs"] == 255.0 and entry["passed"] is False


@pytest.mark.parametrize("dtype", [np.int64, np.uint64])
def test_assert_close_logging_keeps_integer_differences_above_2_pow_53(
    tmp_path, monkeypatch, dtype
):
    log = tmp_path / "tol.jsonl"
    monkeypatch.setenv("MANIPULAPY_TOLERANCE_LOG", str(log))
    actual = np.array([2**53 + 1], dtype=dtype)
    desired = np.array([2**53], dtype=dtype)
    # rtol 1e-7 accepts this pair; the log must still record the true error.
    tt.assert_close(actual, desired, tier="standard")
    entry = _last_entry(log)
    assert entry["max_abs"] == 1.0 and entry["passed"] is True
    assert entry["max_rel"] == pytest.approx(1.0 / 2**53)


def test_assert_close_logs_max_rel_only_above_the_applied_atol(tmp_path, monkeypatch):
    # The near-zero element passes through atol. Its 1e-9 / 1e-12 would
    # otherwise be the logged max_rel, which then cannot set an rtol.
    log = tmp_path / "tol.jsonl"
    monkeypatch.setenv("MANIPULAPY_TOLERANCE_LOG", str(log))
    actual = [1.0 + 1e-9, 1e-12 + 1e-9]
    tt.assert_close(actual, [1.0, 1e-12], tier="standard", rtol=1e-7, atol=1e-8)
    entry = _last_entry(log)
    assert entry["max_rel"] == pytest.approx(1e-9, rel=1e-3)
    assert entry["max_abs"] == pytest.approx(1e-9, rel=1e-3)  # over all elements


@pytest.mark.parametrize("special", [np.inf, -np.inf, np.nan])
def test_assert_close_measures_matching_nonfinite_entries_as_exact(
    tmp_path, monkeypatch, special
):
    # The assertion passes equal infs (and NaN pairs, as assert_allclose's
    # equal_nan does); inf - inf must not make the logged maxima NaN, which
    # summarize_tolerances would then carry as the tier's maximum.
    log = tmp_path / "tol.jsonl"
    monkeypatch.setenv("MANIPULAPY_TOLERANCE_LOG", str(log))
    tt.assert_close([special, 1.0 + 2e-9], [special, 1.0], tier="standard", rtol=1e-8)
    entry = _last_entry(log)
    assert entry["passed"] is True
    assert entry["max_abs"] == pytest.approx(2e-9, rel=1e-3)
    assert entry["max_rel"] == pytest.approx(2e-9, rel=1e-3)


@pytest.mark.parametrize(
    ("actual", "desired"),
    [([0.0, 2.0], [1e-8, 2.0]), ([1e-9, 0.0], [0.0, 5e-9])],
    ids=["at-atol", "below-atol"],
)
def test_assert_close_logs_zero_max_rel_when_no_element_is_above_atol(
    tmp_path, monkeypatch, actual, desired
):
    log = tmp_path / "tol.jsonl"
    monkeypatch.setenv("MANIPULAPY_TOLERANCE_LOG", str(log))
    tt.assert_close(actual, desired, tier="standard", atol=1e-8)
    entry = _last_entry(log)
    assert entry["max_rel"] == 0.0
    assert entry["max_abs"] == pytest.approx(np.abs(np.subtract(actual, desired)).max())


def test_assert_close_judges_max_rel_by_the_tier_atol_on_tpu(tmp_path, monkeypatch):
    # The caller's atol is 0, but on TPU the standard tier applies 1e-7.
    log = tmp_path / "tol.jsonl"
    monkeypatch.setenv("MANIPULAPY_TOLERANCE_LOG", str(log))
    monkeypatch.setattr(tt, "on_tpu", lambda: True)
    tt.assert_close([2.0, 0.0], [2.0 * (1 + 1e-9), 5e-8], tier="standard")
    entry = _last_entry(log)
    assert entry["atol"] == 1e-7
    assert entry["max_rel"] == pytest.approx(1e-9, rel=1e-3)
    assert entry["max_abs"] == pytest.approx(5e-8)


def test_assert_close_keeps_the_assertion_error_on_shape_mismatch(
    tmp_path, monkeypatch
):
    log = tmp_path / "tol.jsonl"
    monkeypatch.setenv("MANIPULAPY_TOLERANCE_LOG", str(log))
    with pytest.raises(AssertionError):
        tt.assert_close(np.zeros(2), np.zeros(3), tier="standard")
    entry = _last_entry(log)
    assert entry["passed"] is False
    assert entry["max_abs"] is None and entry["max_rel"] is None


def test_on_tpu_reads_an_already_imported_jax(monkeypatch):
    fake = types.SimpleNamespace(default_backend=lambda: "tpu")
    monkeypatch.setitem(sys.modules, "jax", fake)
    assert tt.on_tpu() is True
    fake.default_backend = lambda: "cpu"
    assert tt.on_tpu() is False


def test_on_tpu_is_false_without_jax_in_sys_modules(monkeypatch):
    monkeypatch.delitem(sys.modules, "jax", raising=False)
    assert tt.on_tpu() is False


def test_assert_close_uses_the_tier_tolerance_on_tpu(monkeypatch):
    desired = np.array([1.0])
    actual = desired * (1 + 5e-7)  # inside standard (1e-6), outside rtol=1e-8
    monkeypatch.setattr(tt, "on_tpu", lambda: False)
    with pytest.raises(AssertionError):
        tt.assert_close(actual, desired, tier="standard", rtol=1e-8)
    monkeypatch.setattr(tt, "on_tpu", lambda: True)
    tt.assert_close(actual, desired, tier="standard", rtol=1e-8)
